//! Partition a sealed meeting passage on the original recording clock.

use super::{MAX_DECODE_SAMPLES, RATE, saved_bounds, sha256_hex};
use crate::{
    alignment,
    document::{Job, JobKind, Segment},
    edit, languages,
    timing::{self, ActivityRegion, SpeakerActivity},
    timing_policy::TIMING_UNIT_POLICY_ID,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Keep a short lead-in or tail with the voices that actually overlap.
pub(crate) const SHORT_CONTEXT_SAMPLES: i64 = 5 * RATE / 2;

/// Reuse supplied-text timing only where both sides of every cut have unambiguous
/// word boundaries. Concatenating the results recovers the exact original text.
pub fn split(job: &Job, segment: &Segment) -> Option<Vec<Segment>> {
    partition(job, segment, true)
}

/// Audio-only inputs for a fresh decode. These have **no words**. Never publish
/// these placeholders or splice a partial result into the saved transcript.
pub fn windows(job: &Job, segment: &Segment) -> Option<Vec<Segment>> {
    partition(job, segment, false)
}

pub(super) fn activity(job: &Job, row: &Segment, start: i64, end: i64) -> Option<SpeakerActivity> {
    let mode = row.rest.get("language_mode")?;
    let epoch = row.rest.get("language_epoch")?.as_i64()?;
    if job.kind != JobKind::Meeting
        || !matches!(job.status.as_str(), "ready" | "finishing")
        || row.canonical_utterance_id.as_ref()? != &row.id
        || row.id.is_empty()
        || row.machine_revision? < 0
        || row.audio_revision? < 0
        || epoch < 0
        || row.rest.get("finalized")? != true
        || row.rest.get("start_sample")? != start
        || row.rest.get("end_sample")? != end
        || end > u32::MAX as i64
        || row
            .rest
            .get("canonical_text_end_sample")
            .is_some_and(|v| v != end)
        || row
            .rest
            .get("audio_anchor")
            .is_some_and(|a| a["start_sample"] != start || a["end_sample"] != end)
        || row.rest.get("deleted").is_some_and(|v| v != false)
        || row.rest.contains_key("canonical_text_boundary_sample")
        || row.rest.contains_key("canonical_unresolved")
        || row.rest.contains_key("refinement_issue")
        || row.rest.contains_key("audio_state")
        || row.refinement_state.as_deref() == Some("edited")
        || !crate::import::complete_transcription(row.transcription_review.as_ref())
        || row.retry_candidate.is_some()
        || row.separation_candidate.is_some()
        || row.separation.is_some()
        || row.review_resolution.is_some()
        || row.text.trim().is_empty()
        || !languages::is_supported(row.language.as_deref()?)
        || (mode != languages::AUTOMATIC && mode.as_str() != row.language.as_deref())
        || job
            .extra
            .get("separation_attempts")
            .is_some_and(|a| a.get(&row.id).is_some())
    {
        return None;
    }
    if let Some(history) = job.extra.get("language_history") {
        let mut current = None;
        for setting in history.as_array()? {
            let at = setting["start_sample"].as_i64()?;
            if at <= start {
                current = Some(setting);
            } else if at < end {
                return None;
            }
        }
        let current = current?;
        if current["epoch"] != epoch || &current["language"] != mode {
            return None;
        }
    }

    let tracks = source_tracks(job, row)?;
    let activity: SpeakerActivity = serde_json::from_value(row.speaker_activity.clone()?).ok()?;
    if activity.audio_revision != row.audio_revision? || activity.observed_end_sample != Some(end) {
        return None;
    }
    let mut cursor = start;
    for region in &activity.regions {
        if region.start_sample != cursor || region.end_sample <= cursor || region.end_sample > end {
            return None;
        }
        let mut seen = BTreeSet::new();
        for speaker in &region.speakers {
            let index = speaker.strip_prefix("speaker_")?.parse::<u64>().ok()?;
            if !tracks.contains(&index) || !super::single_speaker(speaker) || !seen.insert(index) {
                return None;
            }
        }
        cursor = region.end_sample;
    }
    (cursor == end).then_some(activity)
}

fn source_tracks(job: &Job, row: &Segment) -> Option<std::ops::Range<u64>> {
    let base = match (&row.capture_source, job.extra.get("capture_source_catalog")) {
        (None, None) if job.extra.get("sources")?.as_array()?.len() == 1 => 0,
        (Some(binding), Some(catalog))
            if binding["catalog_sha256"] == sha256_hex(&serde_json::to_vec(catalog).ok()?)
                && binding["source_revision"] == 1
                && catalog["job_id"] == job.id.as_str() =>
        {
            match binding["source_id"].as_str()? {
                "microphone_clean" => 0,
                "system" => 32,
                _ => return None,
            }
        }
        _ => return None,
    };
    let generation = row
        .rest
        .get("stream_generation")
        .unwrap_or(&Value::from(0))
        .as_u64()?;
    let base = generation.checked_mul(64)?.checked_add(base)?;
    Some(base..base.checked_add(32)?)
}

// Silence stays on the clock. Repeated observations of the same owner do not
// make separate turns. A short solo next to an overlap of that pair supplies
// useful context instead of becoming a fragment between two estimates.
fn runs(activity: &SpeakerActivity) -> Vec<ActivityRegion> {
    let mut runs: Vec<ActivityRegion> = Vec::new();
    for region in activity.regions.iter().filter(|r| !r.speakers.is_empty()) {
        if let Some(last) = runs.last_mut()
            && last.speakers == region.speakers
        {
            last.end_sample = region.end_sample;
        } else {
            runs.push(region.clone());
        }
    }
    // Only a genuine pair can take context. Do not propagate through a
    // succession of short solo responses by using an already expanded run.
    let original = runs.clone();
    for (i, solo) in original.iter().enumerate() {
        if solo.speakers.len() != 1 || solo.end_sample - solo.start_sample >= SHORT_CONTEXT_SAMPLES
        {
            continue;
        }
        if let Some(pair) = original[..i]
            .last()
            .into_iter()
            .chain(original.get(i + 1))
            .find(|pair| includes(pair, solo))
        {
            runs[i].speakers = pair.speakers.clone();
        }
    }
    runs.dedup_by(|later, earlier| {
        if earlier.speakers != later.speakers {
            return false;
        }
        earlier.end_sample = later.end_sample;
        true
    });
    runs
}

fn includes(pair: &ActivityRegion, solo: &ActivityRegion) -> bool {
    pair.speakers.len() == 2
        && solo.speakers.len() == 1
        && pair.speakers.contains(&solo.speakers[0])
}

/// Validate the original alignment against the entire text, speaker activity
/// and canonical receipt. Unresolved words remain present with null samples.
/// The caller still owns verification of the physical audio against its digest.
pub fn checked_words(row: &Segment) -> Option<&[Value]> {
    let (start, limit) = super::segment_bounds(row).ok()?;
    if limit <= start
        || limit > u32::MAX as i64
        || row.rest.get("start_sample")? != start
        || row.rest.get("end_sample")? != limit
        || row.canonical_utterance_id.as_ref()? != &row.id
        || row.audio_revision? < 0
        || row.machine_revision? < 0
        || !languages::is_supported(row.language.as_deref()?)
    {
        return None;
    }
    let receipt = row.rest.get("reading_alignment")?;
    if receipt["language"].as_str() != row.language.as_deref()
        || receipt["audio_anchor"] != *row.rest.get("text_audio_anchor")?
        || receipt["audio_float32_sha256"].as_str()?
            != row.rest.get("audio_float32_sha256")?.as_str()?
    {
        return None;
    }
    // Re-project instead of trusting a stale reading view. This binds the source,
    // revisions, language epoch, text, model, raw offsets and the entire activity map.
    let mut projected = row.clone();
    edit::clear_alignment_bundle(&mut projected);
    alignment::attach(&mut projected, receipt.clone());
    if projected.reading_turn_provenance.as_ref()? != row.reading_turn_provenance.as_ref()?
        || projected.reading_turns != row.reading_turns
    {
        return None;
    }
    let words = receipt["words"].as_array()?;
    let complete = receipt["complete"].as_bool()?;
    if receipt["status"] != if complete { "aligned" } else { "partial" } {
        return None;
    }
    let mut through = start;
    let units = timing::raw_units(&row.text, TIMING_UNIT_POLICY_ID).ok()?;
    if words.len() != units.len() || words.is_empty() {
        return None;
    }
    for (word, unit) in words.iter().zip(units) {
        if word["start_utf16"] != unit.start_utf16 || word["end_utf16"] != unit.end_utf16 {
            return None;
        }
        if !complete
            && matches!(word["status"].as_str(), Some("unresolved" | "not_acoustic"))
            && word.get("start_sample")?.is_null()
            && word.get("end_sample")?.is_null()
        {
            continue;
        }
        let start = word["start_sample"].as_i64()?;
        let end = word["end_sample"].as_i64()?;
        if word["status"] != "aligned" || start < through || end <= start || end > limit {
            return None;
        }
        through = end;
    }
    Some(words)
}

// Prefer up to one second of solo context on either side of a pair, but never
// cross a different voice, a word, or a gap in the timing evidence.
fn cut(words: Option<&[Value]>, low: i64, high: i64, target: i64) -> Option<(i64, usize)> {
    let Some(words) = words else {
        return Some((target, 0));
    };
    words
        .windows(2)
        .enumerate()
        .filter_map(|(index, pair)| {
            let a = low.max(pair[0]["end_sample"].as_i64()?);
            let b = high.min(pair[1]["start_sample"].as_i64()?);
            (a <= b).then(|| (target.clamp(a, b), index + 1))
        })
        .min_by_key(|(at, _)| at.abs_diff(target))
}

fn partition(job: &Job, row: &Segment, timed: bool) -> Option<Vec<Segment>> {
    let (start, end) = saved_bounds(row).ok()?;
    let activity = activity(job, row, start, end)?;
    let runs = runs(&activity);
    if runs.len() < 2
        && !(runs
            .first()
            .is_some_and(|r| matches!(r.speakers.len(), 2 | 3))
            && end - start > MAX_DECODE_SAMPLES)
    {
        return None;
    }
    let words = if timed {
        Some(checked_words(row)?)
    } else {
        None
    };
    let mut cuts = vec![(start, 0)];
    for adjacent in runs.windows(2) {
        let (a, b) = (&adjacent[0], &adjacent[1]);
        let low = a.end_sample - if includes(b, a) { RATE } else { 0 };
        let high = b.start_sample + if includes(a, b) { RATE } else { 0 };
        let target = if low < a.end_sample {
            low
        } else if high > b.start_sample {
            high
        } else {
            low.midpoint(high)
        };
        cuts.push(cut(words, low, high, target)?);
    }
    cuts.push((end, words.map_or(0, <[Value]>::len)));
    let initial = row
        .rest
        .get("initial_speaker_activity")
        .map(|v| serde_json::from_value::<SpeakerActivity>(v.clone()))
        .transpose()
        .ok()?;
    let template = template(row);
    let mut pieces = Vec::new();
    let mut push = |a, b, first, last| {
        let mut part = piece(&template, &activity, a, b)?;
        if let Some(initial) = &initial {
            let historical = clip(initial, a, b);
            part.rest.insert(
                "initial_speaker_activity".into(),
                serde_json::from_str(&timing::activity_json(Some(&historical))).ok()?,
            );
        }
        if let Some(words) = words {
            attach_words(&mut part, row, words.get(first..last)?, first, last)?;
        }
        part.review = Some(!crate::review::review_reason(&part).is_empty());
        pieces.push(part);
        Some(())
    };
    for bounds in cuts.windows(2) {
        let (mut a, mut first) = bounds[0];
        let (b, last) = bounds[1];
        while b - a > MAX_DECODE_SAMPLES {
            let target = a + MAX_DECODE_SAMPLES - RATE;
            let (stop, next) = cut(
                words,
                target - RATE,
                (a + MAX_DECODE_SAMPLES).min(b - RATE / 2),
                target,
            )?;
            push(a, stop, first, next)?;
            (a, first) = (stop, next);
        }
        push(a, b, first, last)?;
    }
    Some(pieces)
}

fn template(row: &Segment) -> Segment {
    let mut part = row.clone();
    edit::clear_alignment_bundle(&mut part);
    part.rest.retain(|key, _| {
        matches!(
            key.as_str(),
            "canonical_state"
                | "canonical_machine_revision"
                | "language_epoch"
                | "language_mode"
                | "language_generation"
                | "stream_generation"
                | "finalized"
                | "voice_eligible"
        )
    });

    part.text.clear();
    part.speaker_activity = None;
    part.acoustic_evidence = None;
    part
}

fn clip(activity: &SpeakerActivity, start: i64, end: i64) -> SpeakerActivity {
    let first = activity
        .regions
        .partition_point(|region| region.end_sample <= start);
    let regions = activity.regions[first..]
        .iter()
        .take_while(|r| r.start_sample < end)
        .map(|r| ActivityRegion {
            start_sample: r.start_sample.max(start),
            end_sample: r.end_sample.min(end),
            speakers: r.speakers.clone(),
        })
        .collect();
    SpeakerActivity {
        regions,
        observed_end_sample: activity.observed_end_sample.map(|at| at.clamp(start, end)),
        audio_revision: activity.audio_revision,
    }
}

fn piece(row: &Segment, activity: &SpeakerActivity, start: i64, end: i64) -> Option<Segment> {
    if end - start < RATE / 2 {
        return None;
    }
    let clipped = clip(activity, start, end);
    let regions = &clipped.regions;
    let owners: BTreeSet<_> = regions
        .iter()
        .flat_map(|r| r.speakers.iter().cloned())
        .collect();
    if owners.is_empty() || (owners.len() == 2 && !regions.iter().any(|r| r.speakers.len() == 2)) {
        return None;
    }
    let speaker = if owners.len() == 1 {
        owners.first()?.clone()
    } else {
        "multiple_speakers".into()
    };
    let id = super::utterance_id(&row.id, row.rest["language_epoch"].as_i64()?, start);
    let mut part = row.clone();
    part.id = id.clone();
    part.canonical_utterance_id = Some(id.clone());
    part.start = start as f64 / RATE as f64;
    part.end = end as f64 / RATE as f64;
    part.speaker = speaker;

    if let Some(detection) = &mut part.language_detection {
        for key in ["probes", "context_witnesses"] {
            if let Some(probes) = detection.get_mut(key).and_then(Value::as_array_mut) {
                probes.retain(|probe| {
                    probe["start_sample"].as_i64().is_some_and(|a| a >= start)
                        && probe["end_sample"].as_i64().is_some_and(|b| b <= end)
                });
            }
        }
    }
    part.speaker_activity =
        Some(serde_json::from_str(&timing::activity_json(Some(&clipped))).ok()?);
    let anchor = json!({"start_sample":start,"end_sample":end});
    part.rest.extend([
        ("start_sample".into(), json!(start)),
        ("end_sample".into(), json!(end)),
        ("audio_anchor".into(), anchor),
        ("refinement_window".into(), json!(id)),
        ("speaker_candidates".into(), json!(owners)),
        ("source_speaker_candidates".into(), json!(owners)),
        ("timing".into(), json!("speaker_activity")),
    ]);
    Some(part)
}

fn attach_words(
    part: &mut Segment,
    row: &Segment,
    selected: &[Value],
    first: usize,
    last: usize,
) -> Option<()> {
    let anchor = &part.rest["audio_anchor"];
    let prior = &row.rest["reading_alignment"];
    let from = if first == 0 {
        0
    } else {
        selected.first()?["start_char"].as_u64()? as usize
    };
    let to = match prior["words"].get(last) {
        Some(next) => next["start_char"].as_u64()? as usize,
        None => row.text.chars().count(),
    };
    part.text = row
        .text
        .chars()
        .skip(from)
        .take(to.checked_sub(from)?)
        .collect();
    if part.text.trim().is_empty() {
        return None;
    }
    let mut adjusted = selected.to_vec();
    let units = timing::raw_units(&part.text, TIMING_UNIT_POLICY_ID).ok()?;
    if units.len() != adjusted.len() {
        return None;
    }
    for (word, unit) in adjusted.iter_mut().zip(units) {
        // Aliases inside CTC words carry offsets into the complete parent.
        word.as_object_mut()?.remove("acoustic_aliases");
        word["start_char"] = json!(unit.start_char);
        word["end_char"] = json!(unit.end_char);
        word["start_utf16"] = json!(unit.start_utf16);
        word["end_utf16"] = json!(unit.end_utf16);
    }
    let complete = adjusted.iter().all(|w| w["status"] == "aligned");
    // These are selected word envelopes. Frame indices and the digest of
    // the whole audio cannot serve as evidence of a new physical decode.
    let mut receipt = json!({
        "raw_text":part.text, "text_sha256":sha256_hex(part.text.as_bytes()),
        "audio_anchor":anchor,"words":adjusted, "complete":complete,
        "status":if complete {"aligned"}else{"partial"},
        "alignment_backend":"speakerdesk-selected-turn",
        "source_alignment":{"utterance_id":row.id,"audio_anchor":prior["audio_anchor"],
            "audio_float32_sha256":prior["audio_float32_sha256"],"text_sha256":prior["text_sha256"],
            "start_char":from,"end_char":to}
    });
    for key in [
        "schema_version",
        "text_source",
        "offset_unit",
        "timing_kind",
        "language",
        "model_sha256",
        "provider_id",
        "provider_identity_sha256",
        "candidate_runtime",
        "frame_calibration_id",
        "score_calibration_id",
        "normalization_policy_id",
        "timing_unit_policy_id",
        "qualified_scope",
        "timing_accuracy_calibrated_languages",
        "linguistic_word_claim",
        "non_speech_proof",
    ] {
        if let Some(value) = prior.get(key) {
            receipt[key] = value.clone();
        }
    }
    part.rest.insert(
        "canonical_text_end_sample".into(),
        anchor["end_sample"].clone(),
    );
    alignment::attach(part, receipt);
    part.rest.remove("audio_float32_sha256");
    part.reading_turn_provenance.as_ref()?;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{separation, timing_policy::NANO};

    // One word per second, including a non-BMP character and retained spacing.
    fn passage(speakers: &[&[usize]]) -> (Job, Segment) {
        let job: Job = serde_json::from_value(json!({
            "id":"0123456789abcdef0123456789abcdef", "kind":"meeting", "status":"ready",
            "name":"Weekly", "language":"en", "created":0, "updated":0, "sources":["microphone"],
            "language_history":[{"epoch":0,"start_sample":0,"language":"en"}]
        }))
        .unwrap();
        let text = [
            "Three", "more", "☕️", "and", "𠀀", "then", "we", "go.", "Again?", "Sure!",
        ][..speakers.len()]
            .join("  ");
        let start = 5 * RATE;
        let end = start + speakers.len() as i64 * RATE;
        let at = |i: usize| start + i as i64 * RATE;
        let regions: Vec<_> = speakers
            .iter()
            .enumerate()
            .map(|(i, names)| {
                json!({
                    "start_sample":at(i), "end_sample":at(i+1),
                    "speakers":names.iter().map(|n| format!("speaker_{n}")).collect::<Vec<_>>()
                })
            })
            .collect();
        let mut row: Segment = serde_json::from_value(json!({
            "id":"anchor","canonical_utterance_id":"anchor","canonical_state":"sealed","finalized":true,
            "start":start as f64/RATE as f64,"end":end as f64/RATE as f64,"start_sample":start,"end_sample":end,
            "language":"en","language_mode":"en","language_epoch":0,"speaker":"multiple_speakers",
            "audio_revision":3,"machine_revision":2,"text":text,"canonical_text_end_sample":end,
            "speaker_activity":{"audio_revision":3,"observed_end_sample":end,"regions":regions}
        })).unwrap();
        let words:Vec<_> = timing::raw_units(&text,TIMING_UNIT_POLICY_ID).unwrap().into_iter().enumerate().map(|(i,u)|json!({
            "text":u.text, "start_char":u.start_char, "end_char":u.end_char, "start_utf16":u.start_utf16, "end_utf16":u.end_utf16,
            "unit_kind":u.unit_kind.as_str(),"status":"aligned","start_sample":at(i)+4800,"end_sample":at(i)+11200
        })).collect();
        alignment::attach(
            &mut row,
            json!({
                "audio_anchor":{"start_sample":start,"end_sample":end},"audio_float32_sha256":sha256_hex(b"whole"),
                "raw_text":text,"text_sha256":sha256_hex(text.as_bytes()),"language":"en","status":"aligned","complete":true,
                "model_sha256":NANO.model_sha256,"provider_id":NANO.provider_id,"provider_identity_sha256":NANO.provider_identity_sha256,
                "normalization_policy_id":NANO.normalization,"timing_unit_policy_id":TIMING_UNIT_POLICY_ID,
                "frame_calibration_id":NANO.functional_policy_id,"score_calibration_id":NANO.functional_policy_id,"words":words
            }),
        );
        assert!(row.reading_turn_provenance.is_some());
        (job, row)
    }

    #[test]
    fn sequential_turns_preserve_text_and_audio_on_the_source_clock() {
        let (job, mut row) = passage(&[&[0], &[0], &[], &[1], &[1], &[1], &[2], &[2]]);
        let mut initial = row.speaker_activity.clone().unwrap();
        initial["regions"][0]["speakers"] = json!(["speaker_3"]);
        row.rest.insert("initial_speaker_activity".into(), initial);
        let parts = split(&job, &row).unwrap();
        assert_eq!(
            parts.iter().map(|p| p.speaker.as_str()).collect::<Vec<_>>(),
            ["speaker_0", "speaker_1", "speaker_2"]
        );
        assert_eq!(
            parts.iter().map(|p| p.text.as_str()).collect::<String>(),
            row.text
        );
        assert_eq!(parts[0].start, row.start);
        assert_eq!(
            parts[0].rest["initial_speaker_activity"]["regions"][0]["speakers"],
            json!(["speaker_3"])
        );
        assert_eq!(
            parts[0].rest["initial_speaker_activity"]["observed_end_sample"],
            parts[0].rest["end_sample"]
        );
        assert_eq!(parts.last().unwrap().end, row.end);
        assert!(
            parts
                .windows(2)
                .all(|w| w[0].end == w[1].start && w[0].id != w[1].id)
        );
        for p in &parts {
            assert!(crate::live::SavedRefinement::new(p).is_ok());
            let mut reading: timing::ReadingSegment = serde_json::from_value(json!(p)).unwrap();
            reading.installed_provider_identity = Some(NANO.provider_identity_sha256.into());
            assert!(!timing::validated_turns(&reading).is_empty());
            assert_eq!(
                p.rest["reading_alignment"]["audio_anchor"],
                p.rest["audio_anchor"]
            );
            assert_ne!(
                p.rest.get("audio_float32_sha256"),
                row.rest.get("audio_float32_sha256")
            );
            assert_eq!(p.rest["language_epoch"], row.rest["language_epoch"]);
        }
    }

    #[test]
    fn distinct_overlap_pairs_keep_solo_context_without_including_the_third_voice() {
        let (job, row) = passage(&[&[2], &[2], &[0], &[0, 1], &[1], &[1, 2], &[2], &[0], &[0]]);
        assert!(separation::eligible(&job, &row).is_err());
        let parts = split(&job, &row).unwrap();
        let pairs: Vec<_> = parts
            .iter()
            .filter(|p| separation::eligible(&job, p).is_ok())
            .collect();
        assert_eq!(pairs.len(), 2);
        assert_eq!(
            pairs[0].rest["speaker_candidates"],
            json!(["speaker_0", "speaker_1"])
        );
        assert_eq!(
            pairs[1].rest["speaker_candidates"],
            json!(["speaker_1", "speaker_2"])
        );
        assert!(pairs.iter().all(|p| p.end - p.start > 1.0));
        assert_eq!(
            parts.iter().map(|p| p.text.as_str()).collect::<String>(),
            row.text
        );
    }

    #[test]
    fn stale_or_protected_passages_are_not_inputs_to_either_path() {
        let (job, row) = passage(&[&[0], &[0], &[1], &[1]]);
        assert!(split(&job, &row).is_some());
        for case in [
            "edit",
            "deleted",
            "reviewed",
            "retry",
            "accepted",
            "attempted",
            "open",
            "partial",
            "revision",
            "missing_activity",
            "stale_source",
            "wrong_epoch",
            "language_switch",
            "source_switch",
        ] {
            let (mut job, mut row) = (job.clone(), row.clone());
            match case {
                "edit" => row.protected_fields = Some(vec!["speaker".into()]),
                "deleted" => {
                    row.rest.insert("deleted".into(), json!(true));
                }
                "reviewed" => row.review_resolution = Some("words_reviewed".into()),
                "retry" => row.retry_candidate = Some(json!({})),
                "accepted" => {
                    row.separation = Some(separation::Voice {
                        episode_id: "test".into(),
                        original_id: "origin".into(),
                        channel: 0,
                        origin_sample: 0,
                        length_samples: 800000,
                        model: separation::MODEL.into(),
                    })
                }
                "attempted" => {
                    job.extra.insert(
                        "separation_attempts".into(),
                        json!({"anchor":{"first":separation::MODEL}}),
                    );
                }
                "open" => {
                    row.rest.insert("canonical_state".into(), json!("open"));
                }
                "partial" => {
                    row.speaker_activity.as_mut().unwrap()["observed_end_sample"] = json!(8 * RATE)
                }
                "revision" => row.audio_revision = Some(4),
                "missing_activity" => {
                    row.speaker_activity.as_mut().unwrap()["regions"][1]["start_sample"] =
                        json!(6 * RATE + 1)
                }
                "stale_source" => row.capture_source = Some(json!({"source_id":"system"})),
                "wrong_epoch" => {
                    row.rest.insert("language_epoch".into(), json!(1));
                }
                "language_switch" => job
                    .extra
                    .get_mut("language_history")
                    .unwrap()
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"start_sample":7*RATE,"epoch":1,"language":"de"})),
                "source_switch" => {
                    row.speaker_activity.as_mut().unwrap()["regions"][1]["speakers"] =
                        json!(["speaker_33"])
                }
                _ => unreachable!(),
            }
            assert!(split(&job, &row).is_none(), "{case}");
            assert!(windows(&job, &row).is_none(), "{case}");
        }
    }

    #[test]
    fn cuts_need_fresh_word_evidence_on_both_sides() {
        let (job, row) = passage(&[&[0], &[0], &[1], &[1]]);
        for case in [
            "crossing",
            "missing",
            "stale",
            "bad_text",
            "wrong_source",
            "provider",
            "audio_hash",
        ] {
            let mut row = row.clone();
            let mut receipt = row.rest["reading_alignment"].clone();
            match case {
                "crossing" => receipt["words"][1]["end_sample"] = json!(7 * RATE + 160),
                "missing" => {
                    receipt["words"][2]["status"] = json!("unresolved");
                    receipt["words"][2]["start_sample"] = Value::Null;
                    receipt["words"][2]["end_sample"] = Value::Null;
                    receipt["complete"] = json!(false);
                    receipt["status"] = json!("partial");
                }
                "stale" => row.machine_revision = Some(4),
                "bad_text" => row.text.push('!'),
                "wrong_source" => {
                    row.reading_turn_provenance.as_mut().unwrap()["capture_source"] =
                        json!("system")
                }
                "provider" => receipt["provider_id"] = json!("unknown"),
                "audio_hash" => receipt["audio_float32_sha256"] = json!(sha256_hex(b"unrelated")),
                _ => unreachable!(),
            }
            if matches!(case, "crossing" | "missing") {
                alignment::attach(&mut row, receipt);
            } else {
                row.rest.insert("reading_alignment".into(), receipt);
            }
            assert!(split(&job, &row).is_none(), "{case}");
        }
    }

    #[test]
    fn three_simultaneous_voices_stay_together_beside_a_separable_pair() {
        let (job, row) = passage(&[&[0, 1], &[0, 1], &[0, 1, 2], &[0, 1, 2], &[2], &[2]]);
        let parts = split(&job, &row).unwrap();
        assert_eq!(parts.len(), 3);
        assert!(separation::eligible(&job, &parts[0]).is_ok());
        assert!(separation::eligible(&job, &parts[1]).is_ok());
        assert_eq!(
            parts[1].rest["speaker_candidates"],
            json!(["speaker_0", "speaker_1", "speaker_2"])
        );
        assert_eq!(parts[1].text, "☕️  and  ");
        assert_eq!(parts[2].speaker, "speaker_2");
    }

    #[test]
    fn long_source_bound_overlap_without_timing_has_only_bounded_blank_decode_inputs() {
        let (mut job, mut row) = passage(&[&[32, 33]]);
        let catalog = json!({"job_id":job.id,"sources":[{"source_id":"microphone_clean"},{"source_id":"system"}]});
        row.capture_source = Some(
            json!({"source_id":"system","source_revision":1,"catalog_sha256":sha256_hex(&serde_json::to_vec(&catalog).unwrap())}),
        );
        job.extra.insert("capture_source_catalog".into(), catalog);
        job.extra
            .insert("sources".into(), json!(["microphone", "system"]));
        row.end = 57.0;
        for key in ["end_sample", "canonical_text_end_sample"] {
            row.rest.insert(key.into(), json!(57 * RATE));
        }
        row.speaker_activity.as_mut().unwrap()["regions"][0]["end_sample"] = json!(57 * RATE);
        row.speaker_activity.as_mut().unwrap()["observed_end_sample"] = json!(57 * RATE);
        edit::clear_alignment_bundle(&mut row);
        row.rest.remove("text_audio_anchor");
        assert!(split(&job, &row).is_none());
        let parts = windows(&job, &row).unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!((parts[0].start, parts[2].end), (row.start, row.end));
        assert!(parts.windows(2).all(|p| p[0].end == p[1].start));
        for p in parts {
            assert_eq!(p.capture_source, row.capture_source);
            assert!(p.text.is_empty() && p.reading_turn_provenance.is_none());
            assert!(separation::eligible(&job, &p).is_ok());
            assert!(crate::live::SavedRefinement::new(&p).is_ok());
        }
        job.extra.get_mut("capture_source_catalog").unwrap()["job_id"] = json!("other");
        assert!(windows(&job, &row).is_none());
    }
}
