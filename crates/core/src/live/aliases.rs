//! Reconcile a split anonymous voice after Stop. Only original, independently
//! observed solo speech contributes. No person or profile enters this pass.
use super::{RATE, round_samples, saved_bounds, single_speaker, turns};
use crate::{
    audio::RecordingReader,
    document::{Document, Job, Segment},
    error::ChildError,
    ipc::VoiceEmbedding,
    models::Models,
    people::is_unassigned_speaker_label,
    timing::{self, SpeakerActivity},
    voice::{self, Calibration},
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// The operation owner supplies its ordinary voice policy and opens each
/// passage's verified input. Recheck the entire snapshot before publishing.
pub fn reconcile<M: Models + ?Sized>(
    models: &M,
    job: &Job,
    policy: &Calibration,
    mut open: impl FnMut(&Segment) -> Option<RecordingReader>,
) -> Result<Option<Document>, ChildError> {
    let Some(samples) = job
        .duration
        .map(round_samples)
        .and_then(|n| u32::try_from(n).ok())
    else {
        return Ok(None);
    };
    compare(job, policy, |row, a, b| {
        let Some(file) = open(row) else {
            return Ok(None);
        };
        if file.import_samples().ok() != Some(samples) {
            return Ok(None);
        }
        let Ok(audio) = file.read_samples(a, b, samples) else {
            return Ok(None);
        };
        match models.embed_voice(&audio) {
            Ok(embedding) => Ok(Some(embedding)),
            Err(e) if e.is_lifecycle_failure() => Err(e),
            Err(_) => Ok(None),
        }
    })
}

fn borrowed(value: &Value) -> bool {
    match value {
        Value::Object(o) => o.contains_key("context_evidence") || o.values().any(borrowed),
        Value::Array(a) => a.iter().any(borrowed),
        _ => false,
    }
}

#[derive(Default)]
struct Source<'a> {
    end: i64,
    // Keep at most one clean range from each independent canonical passage.
    clips: BTreeMap<String, Vec<(&'a Segment, u32, u32)>>,
    together: BTreeSet<(String, String)>,
}

fn sources(job: &Job) -> Option<BTreeMap<&str, Source<'_>>> {
    let doc = job.document.as_ref()?;
    if job.status != "ready"
        || doc.provenance.as_ref()?["mode"] != "live_phrase_windows"
        || doc.provenance.as_ref()?["kind"] != "local_inference"
        || doc.edited_at.is_some()
        || !doc.diarization.is_empty()
        || job
            .extra
            .get("live_stream_generation")
            .is_some_and(|g| g != 0)
        || [
            "capture_repaired_from_sample",
            "speaker_assignments",
            "voice_checks",
            "voice_suggestions",
            "dismissed_identity_suggestions",
            "passage_separation",
            "separation_history",
        ]
        .iter()
        .any(|key| job.extra.contains_key(*key))
        || doc
            .speakers
            .iter()
            .any(|(id, name)| single_speaker(id) && !is_unassigned_speaker_label(name))
    {
        return None;
    }
    let mut sources = BTreeMap::<&str, Source>::new();
    for row in &doc.segments {
        if row.rest.get("stream_generation")? != 0
            || row.rest.contains_key("initial_speaker_activity")
            || row.language_detection.as_ref().is_some_and(borrowed)
        {
            return None;
        }
        let (start, end) = saved_bounds(row).ok()?;
        let activity = turns::activity(job, row, start, end)?;
        let source = row
            .capture_source
            .as_ref()
            .map_or(Some("original"), |s| s["source_id"].as_str())?;
        let group = sources.entry(source).or_default();
        if start < group.end {
            return None;
        }
        group.end = end;
        let mut owners = BTreeSet::new();
        for region in &activity.regions {
            for owner in &region.speakers {
                if !doc.speakers.contains_key(owner) {
                    return None;
                }
                owners.insert(owner);
                for other in &region.speakers {
                    if owner != other {
                        group.together.insert((owner.clone(), other.clone()));
                    }
                }
            }
        }
        if row.rest.get("source_speaker_candidates")? != &json!(owners)
            || row.rest.get("speaker_candidates")? != &json!(owners)
            || row.speaker != label(&owners)
        {
            return None;
        }
        let audio: voice::AudioSegment = serde_json::from_value(json!(row)).ok()?;
        for owner in owners {
            let clips = group.clips.entry(owner.clone()).or_default();
            let longest = voice::speaker_audio_ranges(&audio, owner)
                .into_iter()
                .map(|(a, b)| (round_samples(a), round_samples(b)))
                .filter(|(a, b)| b - a >= 2 * RATE)
                .max_by_key(|(a, b)| b - a);
            if let Some((a, b)) = longest {
                clips.push((row, a as u32, b.min(a + 6 * RATE) as u32));
            }
        }
    }
    Some(sources)
}

fn label<T: AsRef<str>>(owners: &BTreeSet<T>) -> &str {
    match owners.len() {
        0 => "unassigned",
        1 => owners.iter().next().unwrap().as_ref(),
        _ => "multiple_speakers",
    }
}

fn similarity(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x * y)
        .sum::<f64>()
        .clamp(-1., 1.)
}

// Each clip must independently beat every alternative, even the strongest
// individual clip of a competing track. An average cannot hide a contradiction.
fn winner(
    vectors: &BTreeMap<String, Vec<Vec<f64>>>,
    id: &str,
    policy: &Calibration,
) -> Option<String> {
    let mut scores = Vec::new();
    for (other, clips) in vectors {
        if other == id {
            continue;
        }
        let mut worst = 1f64;
        let mut best = -1f64;
        for a in &vectors[id] {
            for b in clips {
                let score = similarity(a, b);
                worst = worst.min(score);
                best = best.max(score);
            }
        }
        scores.push((other, worst, best));
    }
    let &(other, worst, _) = scores.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let runner = scores
        .iter()
        .filter(|(track, _, _)| *track != other)
        .map(|s| s.2)
        .fold(0., f64::max);
    (worst >= policy.threshold && worst - runner >= policy.margin).then(|| other.clone())
}

fn compare(
    job: &Job,
    policy: &Calibration,
    mut embed: impl FnMut(&Segment, u32, u32) -> Result<Option<VoiceEmbedding>, ChildError>,
) -> Result<Option<Document>, ChildError> {
    let Some(sources) = sources(job) else {
        return Ok(None);
    };
    let mut aliases = BTreeMap::new();
    for group in sources.values() {
        if !(2..crate::limits::SPEAKER_TRACK_LIMIT - 1).contains(&group.clips.len())
            || group
                .clips
                .values()
                .any(|clips| clips.len() < policy.minimum_clips.max(2))
        {
            continue;
        }
        if group.together.len() == group.clips.len() * (group.clips.len() - 1) {
            continue; // Every pair already spoke simultaneously.
        }
        let mut vectors = BTreeMap::new();
        for (track, clips) in &group.clips {
            let mut samples: Vec<Vec<f64>> = Vec::new();
            // Sample across the meeting, not just consecutive appearances.
            let count = policy.minimum_clips.max(3).min(clips.len());
            for i in 0..count {
                let (row, a, b) = clips[i * (clips.len() - 1) / (count - 1)];
                let Some(result) = embed(row, a, b)? else {
                    return Ok(None);
                };
                if result.model != policy.model || !result.clip.clean {
                    return Ok(None);
                }
                let Ok(v) = voice::normalized(&result.clip.vector, policy.model.dimension) else {
                    return Ok(None);
                };
                if samples
                    .iter()
                    .any(|prev| similarity(prev, &v) < policy.threshold)
                {
                    return Ok(None);
                }
                samples.push(v);
            }
            vectors.insert(track.clone(), samples);
        }
        for id in vectors.keys() {
            let Some(other) = winner(&vectors, id, policy) else {
                continue;
            };
            if group.clips[id][0].1 < group.clips[&other][0].1
                && !group.together.contains(&(id.clone(), other.clone()))
                && winner(&vectors, &other, policy).as_ref() == Some(id)
            {
                aliases.insert(other, id.clone());
            }
        }
    }
    Ok(if aliases.is_empty() {
        None
    } else {
        apply(job.document.as_ref().unwrap(), &aliases)
    })
}

fn apply(doc: &Document, aliases: &BTreeMap<String, String>) -> Option<Document> {
    let mut next = doc.clone();
    for row in &mut next.segments {
        let owners = row.rest["source_speaker_candidates"].as_array()?;
        if !owners
            .iter()
            .any(|s| s.as_str().is_some_and(|id| aliases.contains_key(id)))
        {
            continue;
        }
        let timed = row.reading_turns.is_some() || row.reading_turn_provenance.is_some();
        if timed {
            turns::checked_words(row)?;
        }
        let original = row.speaker_activity.take()?;
        let mut activity: SpeakerActivity = serde_json::from_value(original.clone()).ok()?;
        row.rest.insert("initial_speaker_activity".into(), original);
        let mut owners = BTreeSet::new();
        for region in &mut activity.regions {
            for id in &mut region.speakers {
                if let Some(replacement) = aliases.get(id) {
                    id.clone_from(replacement);
                }
                owners.insert(id.clone());
            }
            region.speakers.sort();
        }
        row.speaker = label(&owners).into();
        row.rest
            .insert("source_speaker_candidates".into(), json!(owners));
        row.rest.insert("speaker_candidates".into(), json!(owners));
        row.machine_revision = Some(row.machine_revision?.checked_add(1)?);
        row.speaker_activity =
            Some(serde_json::from_str(&timing::activity_json(Some(&activity))).ok()?);
        if timed {
            let receipt = row.rest.get("reading_alignment")?.clone();
            row.reading_turns = None;
            row.reading_turn_provenance = None;
            crate::alignment::attach(row, receipt);
            row.reading_turn_provenance.as_ref()?;
        }
        row.review = Some(!crate::review::review_reason(row).is_empty());
    }
    for old in aliases.keys() {
        next.speakers.remove(old)?;
    }
    Some(next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        live::sha256_hex,
        timing_policy::{NANO, TIMING_UNIT_POLICY_ID},
    };

    fn meeting() -> Job {
        let rows:Vec<_>=[0,1,0,1,2,2].into_iter().enumerate().map(|(i,id)|{
            let name=format!("speaker_{id}");
            let start=i as i64*3*RATE;
            let end=start+3*RATE;
            let mut row:Segment=serde_json::from_value(json!({
                "id":format!("s{i}"),"canonical_utterance_id":format!("s{i}"),"canonical_state":"sealed",
                "machine_revision":1,"audio_revision":2,"stream_generation":0,"language_mode":"en","language_epoch":0,
                "speaker":name,"speaker_candidates":[name],"source_speaker_candidates":[name],"language":"en",
                "start":i*3,"end":(i+1)*3,"start_sample":start,"end_sample":end,"text":"Thanks!","finalized":true,
                "speaker_activity":{"audio_revision":2,"observed_end_sample":end,"regions":[{"start_sample":start,"end_sample":end,"speakers":[name]}]}
            })).unwrap();
            crate::alignment::attach(&mut row,json!({
                "audio_anchor":{"start_sample":start,"end_sample":end},"audio_float32_sha256":sha256_hex(b"audio"),
                "language":"en","raw_text":"Thanks!","text_sha256":sha256_hex(b"Thanks!"),
                "model_sha256":NANO.model_sha256,"provider_id":NANO.provider_id,
                "provider_identity_sha256":NANO.provider_identity_sha256,"normalization_policy_id":NANO.normalization,
                "timing_unit_policy_id":TIMING_UNIT_POLICY_ID,"score_calibration_id":NANO.functional_policy_id,
                "frame_calibration_id":NANO.functional_policy_id,"complete":true,"status":"aligned",
                "words":[{"start_sample":start+RATE,"end_sample":end-RATE,"text":"Thanks!",
                    "start_char":0,"end_char":7,"start_utf16":0,"end_utf16":7,"status":"aligned"}]
            }));
            row
        }).collect();
        serde_json::from_value(json!({
            "id":"0123456789abcdef0123456789abcdef","kind":"meeting","status":"ready","name":"Round table",
            "duration":18,"language":"en","sources":["microphone"],"created":0,"updated":0,
            "document":{"provenance":{"kind":"local_inference","mode":"live_phrase_windows"},"segments":rows,
                "speakers":{"speaker_0":"Speaker 1","speaker_1":"Speaker 2","speaker_2":"Speaker 3"}}
        })).unwrap()
    }

    fn policy() -> Calibration {
        let model = voice::VoiceModel::new("fixture", "v1", "a".repeat(64), 3, 16000).unwrap();
        Calibration::new(model, "fixture", 0.8, 0.15, 12, 12, 0., 0., 2).unwrap()
    }

    fn run(job: &Job, case: &str) -> Option<Document> {
        let policy = policy();
        compare(job, &policy, |row, a, b| {
            assert_eq!(b - a, 3 * RATE as u32);
            let mut model = policy.model.clone();
            if case == "different_model" && row.id == "s5" {
                model.revision = "v2".into();
            }
            let index = match (row.speaker.as_str(), case) {
                ("speaker_1", "tie") => 0,
                ("speaker_1", _) => 1,
                ("speaker_2", "distinct") => 2,
                ("speaker_2", "contradiction") if row.id == "s5" => 2,
                _ => 0,
            };
            let mut vector = vec![0.; 3];
            vector[index] = 1.;
            Ok(Some(VoiceEmbedding {
                model,
                clip: voice::ClipEmbedding {
                    clean: case != "unclean",
                    vector,
                },
            }))
        })
        .unwrap()
    }

    #[test]
    fn later_clean_appearances_reunite_a_split_voice_without_changing_words_or_audio() {
        let job = meeting();
        let original = job.document.as_ref().unwrap();
        let doc = run(&job, "return").unwrap();
        let reopened: Document = serde_json::from_value(json!(doc)).unwrap();
        assert_eq!(doc, reopened);
        assert_eq!(doc.speakers.len(), 2);
        assert_eq!(&doc.segments[..4], &original.segments[..4]);
        for (before, after) in original.segments[4..].iter().zip(&doc.segments[4..]) {
            assert_eq!(before.speaker, "speaker_2");
            assert_eq!(after.speaker, "speaker_0");
            assert_eq!(
                (&before.text, before.start, before.end),
                (&after.text, after.start, after.end)
            );
            assert_eq!(
                after.rest["initial_speaker_activity"],
                *before.speaker_activity.as_ref().unwrap()
            );
            assert_eq!(
                after.rest["source_speaker_candidates"],
                json!(["speaker_0"])
            );
            assert_eq!(
                after.reading_turns.as_ref().unwrap()[0]["speaker"],
                "speaker_0"
            );
            assert!(turns::checked_words(after).is_some());
        }
        assert!(!json!(doc).to_string().contains("vector"));
    }

    #[test]
    fn evidence_on_another_input_is_never_a_match_and_cancellation_is_propagated() {
        let mut job = meeting();
        assert!(matches!(
            compare(&job, &policy(), |_, _, _| Err(ChildError::Cancelled)),
            Err(ChildError::Cancelled)
        ));
        let catalog = json!({"job_id":job.id,"sources":[{"source_id":"microphone_clean"},{"source_id":"system"}]});
        let hash = sha256_hex(&serde_json::to_vec(&catalog).unwrap());
        job.extra.insert("capture_source_catalog".into(), catalog);
        job.extra
            .insert("sources".into(), json!(["microphone", "system"]));
        let doc = job.document.as_mut().unwrap();
        doc.speakers.remove("speaker_2");
        doc.speakers.insert("speaker_32".into(), "Speaker 3".into());
        for row in &mut doc.segments {
            let source = if row.speaker == "speaker_2" {
                row.speaker = "speaker_32".into();
                row.speaker_activity.as_mut().unwrap()["regions"][0]["speakers"] =
                    json!(["speaker_32"]);
                for key in ["speaker_candidates", "source_speaker_candidates"] {
                    row.rest.insert(key.into(), json!(["speaker_32"]));
                }
                "system"
            } else {
                "microphone_clean"
            };
            row.capture_source =
                Some(json!({"source_id":source,"source_revision":1,"catalog_sha256":hash}));
            let receipt = row.rest["reading_alignment"].clone();
            crate::alignment::attach(row, receipt);
        }
        assert_eq!(sources(&job).unwrap().len(), 2);
        assert!(run(&job, "return").is_none());
    }

    #[test]
    fn similar_scores_cannot_override_counterevidence_or_protected_state() {
        let job = meeting();
        for case in [
            "tie",
            "distinct",
            "contradiction",
            "unclean",
            "different_model",
        ] {
            assert!(run(&job, case).is_none(), "{case}");
        }
        for case in [
            "simultaneous",
            "named",
            "protected",
            "old_revision",
            "missing_repeat",
            "stale_time",
            "repaired",
            "borrowed",
            "pending",
        ] {
            let mut job = job.clone();
            let doc = job.document.as_mut().unwrap();
            let row = &mut doc.segments[4];
            match case {
                "simultaneous" => {
                    let mut both = doc.segments[0].clone();
                    both.id = "extra".into();
                    both.canonical_utterance_id = Some(both.id.clone());
                    both.start = 18.;
                    both.end = 21.;
                    both.rest.insert("start_sample".into(), json!(18 * RATE));
                    both.rest.insert("end_sample".into(), json!(21 * RATE));
                    both.speaker = "multiple_speakers".into();
                    for key in ["source_speaker_candidates", "speaker_candidates"] {
                        both.rest
                            .insert(key.into(), json!(["speaker_0", "speaker_2"]));
                    }
                    both.speaker_activity = Some(
                        json!({"audio_revision":2,"observed_end_sample":21*RATE,"regions":[
                            {"start_sample":18*RATE,"end_sample":21*RATE,"speakers":["speaker_0","speaker_2"]}
                        ]}),
                    );
                    crate::edit::clear_alignment_bundle(&mut both);
                    doc.segments.push(both);
                    job.duration = Some(21.);
                }
                "named" => {
                    doc.speakers.insert("speaker_0".into(), "Casey".into());
                }
                "protected" => row.protected_fields = Some(vec!["speaker".into()]),
                "old_revision" => row.audio_revision = Some(3),
                "missing_repeat" => {
                    doc.segments.pop();
                }
                "stale_time" => {
                    row.reading_turn_provenance.as_mut().unwrap()["audio_revision"] = json!(17)
                }
                "repaired" => {
                    job.extra
                        .insert("capture_repaired_from_sample".into(), json!(10));
                }
                "borrowed" => {
                    row.language_detection =
                        Some(json!({"probes":[{"decision":{"context_evidence":{}}}]}))
                }
                "pending" => row.retry_candidate = Some(json!({})),
                _ => unreachable!(),
            }
            assert!(run(&job, "return").is_none(), "{case}");
        }
    }
}
