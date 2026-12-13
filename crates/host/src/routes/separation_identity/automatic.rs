//! Keep decisions about transcript quality independent of knowing a speaker’s name.
//! All inference and tentative edits are private until the owner's transaction.
use super::*;
use crate::routes::{OperationGuard, readable_words};
use speakerdesk_core::{separation::Candidate, timing, timing_policy::TIMING_UNIT_POLICY_ID};

pub(crate) fn replaceable(source: &Segment) -> bool {
    !(source.separation_candidate.is_some()
        || source.retry_candidate.is_some()
        || !readable_words(&source.text)
        || source.review_resolution.is_some()
        || source.refinement_state.as_deref() == Some("edited")
        || source.rest.contains_key("refinement_issue")
        || source.rest.contains_key("canonical_unresolved")
        || source
            .protected_fields
            .as_ref()
            .is_some_and(|p| !p.is_empty())
        || source.rest.get("deleted") == Some(&Value::Bool(true))
        || source.rest.get("finalized") == Some(&Value::Bool(false)))
}

/// A voice can have good words without a name. Require distinct speech with
/// support in the original recording, and keep the group all-or-nothing.
pub(crate) fn usable<const N: usize>(
    candidate: &Candidate,
    audio: &SeparatedAudio<N>,
    pcm: &[f32],
) -> bool {
    let source = &candidate.original;
    if !replaceable(source)
        || candidate.voices.len() != N
        || candidate.speech_ranges.len() != N
        || candidate.model != audio.model
        || candidate.voices.iter().any(|v| {
            v.review
                || v.transcription_review.is_some()
                || !speakerdesk_core::languages::is_supported(&v.language)
                || !readable_words(&v.text)
        })
    {
        return false;
    }
    let channels: Vec<_> = candidate.voices.iter().map(|v| words(&v.text)).collect();
    let original = words(&source.text);
    let combined = channels.concat();
    // A decoder hearing several people at once is a weak reference. Only
    // a verified overlap can use a strict majority instead of two thirds.
    // Every attributed solo turn must still survive in order below.
    let shared = common_words(&combined, &original);
    if combined.len() < original.len() || shared * 2 <= original.len() {
        return false;
    }
    if shared * 3 < original.len() * 2
        && !source
            .reading_turns
            .as_ref()
            .and_then(Value::as_array)
            .is_some_and(|turns| turns.iter().any(|turn| turn["attribution"] == "overlap"))
    {
        return false;
    }
    if source.rest.contains_key("reading_alignment")
        || source.reading_turns.is_some()
        || source.reading_turn_provenance.is_some()
    {
        if speakerdesk_core::live::turns::checked_words(source).is_none()
            || source.rest["audio_float32_sha256"] != speakerdesk_core::alignment::pcm_sha256(pcm)
        {
            return false;
        }
        for turn in source
            .reading_turns
            .iter()
            .filter_map(Value::as_array)
            .flatten()
        {
            if turn["attribution"] != "single" {
                continue;
            }
            let solo = words(turn["text"].as_str().unwrap_or_default());
            if !channels.iter().any(|channel| {
                let mut it = channel.iter();
                solo.iter().all(|term| it.any(|word| word == term))
            }) {
                return false;
            }
        }
    }
    let mut masks = vec![0u8; pcm.len()];
    for (i, ranges) in candidate.speech_ranges.iter().enumerate() {
        for &(start, end) in ranges {
            for mask in masks[start..end].iter_mut() {
                *mask |= 1 << i;
            }
        }
    }
    let all = (1u8 << N) - 1;
    for (i, a) in channels.iter().enumerate() {
        let similarity = |other: &[f32], flag: u8| {
            correlation(
                audio.channels[i]
                    .iter()
                    .zip(other)
                    .zip(&masks)
                    .filter_map(|((&x, &y), mask)| (*mask & flag == flag).then_some((x, y))),
            )
        };
        // Both a near-copy of the mixture and a channel unrelated to the
        // recording are poor substitutes for the original.
        if a.is_empty() || !similarity(pcm, 1 << i).is_some_and(|r| (0.1..0.99).contains(&r)) {
            return false;
        }
        for (j, b) in channels[..i].iter().enumerate() {
            if common_words(a, b) * 2 >= a.len().min(b.len())
                || similarity(&audio.channels[j], all).is_none_or(|r| r >= 0.5)
            {
                return false;
            }
        }
    }
    true
}

pub(crate) struct VerifiedPair {
    identity: Identity,
    candidate: Candidate,
    generation: Option<String>,
    matches: [Match; 2],
    cancellation: CancellationToken,
}

impl VerifiedPair {
    pub(crate) fn prepare(
        operation: &OperationGuard,
        models: &dyn ApplicationModels,
        original: &Job,
        candidate: &Candidate,
        audio: &SeparatedAudio,
        pcm: &[f32],
    ) -> Option<Self> {
        let source = &*candidate.original;
        let pending = original.extra.get("passage_separation")?;
        if !operation.current(original)
            || operation.id != original.id
            || pending["id"] != candidate.id
            || pending["segment_id"] != source.id
            || !replaceable(source)
            || candidate.model != audio.model
            || pcm.len() != audio.channels[0].len()
            || !separation::fresh(original, candidate)
            || separation::eligible(original, source).is_err()
            || candidate.voices.iter().any(|v| {
                v.review
                    || v.transcription_review.is_some()
                    || !speakerdesk_core::languages::is_supported(&v.language)
                    || !readable_words(&v.text)
            })
        {
            return None;
        }
        let store = operation.shared.store.lock().expect("jobs");
        let snapshot = Snapshot::automatic(&store, models).ok()?;
        drop(store);
        if !snapshot.enabled || snapshot.policy.is_none() {
            return None;
        }
        let mut identity = Identity::plan(
            &snapshot,
            original,
            source,
            &candidate.id,
            audio,
            candidate.speech_ranges.as_slice().try_into().ok()?,
        )?;
        if audio.channels.iter().any(|channel| {
            correlation(channel.iter().copied().zip(pcm.iter().copied())).is_none_or(|r| r >= 0.99)
        }) {
            return None;
        }
        loop {
            if operation.cancellation.is_cancelled()
                || identity.failed_reference
                || identity.failed_channels.contains(&true)
            {
                return None;
            }
            // Respect Off even between clips. Disabling and re-enabling is
            // terminal for this particular comparison.
            let store = operation.shared.store.lock().expect("jobs");
            if store.preference("voice_recognition_generation").ok()? != snapshot.generation {
                return None;
            }
            drop(store);
            if !identity
                .embed_next(
                    models,
                    &operation.shared.data_dir,
                    &operation.cancellation,
                    audio,
                )
                .ok()?
            {
                break;
            }
        }
        let [Some(a), Some(b)] = identity.propose(&snapshot) else {
            return None;
        };
        let matches = [a, b];
        if !usable_words(candidate, &matches, pcm) {
            return None;
        }
        Some(Self {
            identity,
            matches,
            generation: snapshot.generation,
            candidate: candidate.clone(),
            cancellation: operation.cancellation.clone(),
        })
    }

    /// Called with the candidate already attached to the current row. A failed
    /// second assignment leaves the original and both estimates untouched.
    pub(crate) fn try_accept(&self, current: &mut Job, snapshot: &Snapshot) -> bool {
        let state = &self.identity;
        if self.cancellation.is_cancelled()
            || !snapshot.enabled
            || snapshot.generation != self.generation
            || snapshot.policy.as_ref() != Some(&state.policy)
            || !snapshot.tracks_only
            || current.extra.get("operation_generation")
                != state.original.extra.get("operation_generation")
            || !separation::fresh(current, &self.candidate)
            || !state.references_current(current)
        {
            return false;
        }
        let Some(mut row) = current
            .document
            .as_ref()
            .and_then(|doc| doc.segments.iter().find(|row| row.id == state.source.id))
            .cloned()
        else {
            return false;
        };
        if row.separation_candidate.take().as_deref() != Some(&self.candidate)
            || row != state.source
        {
            return false;
        }
        let mut accepted = current.clone();
        if separation::accept(&mut accepted, &state.source.id, &state.episode).is_err()
            || !self
                .matches
                .iter()
                .enumerate()
                .all(|(channel, matched)| state.assign(&mut accepted, snapshot, channel, matched))
            || self.cancellation.is_cancelled()
        {
            return false;
        }
        *current = accepted;
        true
    }
}

fn words(text: &str) -> Vec<String> {
    timing::raw_units(text, TIMING_UNIT_POLICY_ID)
        .unwrap_or_default()
        .into_iter()
        .map(|unit| {
            unit.text
                .to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

// Each occurrence counts once, including repetitions shared across speakers.
fn common_words(have: &[String], wanted: &[String]) -> usize {
    let mut counts = std::collections::HashMap::new();
    for word in have {
        *counts.entry(word).or_insert(0usize) += 1;
    }
    let mut common = 0;
    for word in wanted {
        if let Some(count) = counts.get_mut(word)
            && *count > 0
        {
            *count -= 1;
            common += 1;
        }
    }
    common
}

fn usable_words(candidate: &Candidate, matches: &[Match; 2], pcm: &[f32]) -> bool {
    let [first, second] = candidate.voices.as_slice() else {
        return false;
    };
    let channels = [words(&first.text), words(&second.text)];
    let [a, b] = &channels;
    if common_words(a, b) * 2 >= a.len().min(b.len()) {
        return false;
    }
    let source = &candidate.original;
    let original = words(&source.text);
    let combined = channels.concat();
    let complete = common_words(&combined, &original) == original.len();
    // Reprojection checks the words, audio anchor, activity, source and
    // revisions. Preserve uncertain and untimed words, even in a passage
    // that also contains overlap.
    if speakerdesk_core::live::turns::checked_words(source).is_none() {
        // No order-only fallback when timing was supplied but failed validation,
        // or when a solo word could end up on the wrong speaker's track.
        if !complete
            || original.is_empty()
            || source.rest.contains_key("reading_alignment")
            || source.reading_turns.is_some()
            || source.reading_turn_provenance.is_some()
            || source
                .speaker_activity
                .as_ref()
                .and_then(|s| s["regions"].as_array())
                .is_none_or(|regions| {
                    regions.iter().any(|r| {
                        r["speakers"]
                            .as_array()
                            .is_none_or(|ids| !ids.is_empty() && ids.len() != 2)
                    })
                })
        {
            return false;
        }
        return [(a, b), (b, a)].into_iter().any(|(first, second)| {
            let mut remaining = first.iter().chain(second);
            original
                .iter()
                .all(|term| remaining.any(|word| word == term))
        });
    }
    if source.rest["audio_float32_sha256"] != speakerdesk_core::alignment::pcm_sha256(pcm) {
        return false;
    }
    let Some(turns) = source.reading_turns.as_ref().and_then(|v| v.as_array()) else {
        return false;
    };
    let mut required = Vec::new();
    let mut supported = [false; 2];
    let mut remaining = channels.each_ref().map(|c| c.iter());
    for turn in turns {
        if turn["attribution"] == "overlap" {
            continue;
        }
        let Some(text) = turn["text"].as_str() else {
            return false;
        };
        let terms = words(text);
        if turn["attribution"] == "single" {
            let Some(channel) = matches
                .iter()
                .position(|m| matches!(&m.target, Target::Track(t) if turn["speaker"] == *t))
            else {
                return false;
            };
            for term in &terms {
                if !remaining[channel].any(|word| word == term) {
                    return false;
                }
                supported[channel] |= !channels[1 - channel].contains(term);
            }
        }
        required.extend(terms);
    }
    complete || (supported == [true, true] && common_words(&combined, &required) == required.len())
}

// Speech admission and the calibrated matcher supply the positive evidence.
// Reject silence, DC and highly correlated outputs even at different gain or
// inverted polarity, using only jointly admitted, observed two-speaker audio.
pub(super) fn distinct_speech<const N: usize>(
    source: &Segment,
    activity: &voice::SpeakerActivity,
    speech_ranges: &[Vec<(usize, usize)>; N],
    audio: &SeparatedAudio<N>,
) -> bool {
    if N != 2 {
        return false;
    }
    let Ok((origin, limit)) = separation::sample_bounds(source) else {
        return false;
    };
    let Ok(limit) = i64::try_from(limit) else {
        return false;
    };
    // Intersect the two validated speech masks with observed overlap on
    // the original sample clock. Each sample can contribute only once.
    let mut mask = vec![0u8; audio.channels[0].len()];
    for (channel, ranges) in speech_ranges.iter().enumerate() {
        for &(start, end) in ranges {
            for v in &mut mask[start..end] {
                *v |= 1 << channel;
            }
        }
    }
    let mut previous = origin as i64;
    for region in &activity.regions {
        let start = region.start_sample;
        let end = region.end_sample;
        if start < previous || end <= start || end > limit || region.speakers.len() > 2 {
            return false;
        }
        previous = end;
        if let [a, b] = region.speakers.as_slice() {
            if a == b {
                return false;
            }
            for v in &mut mask[start as usize - origin as usize..end as usize - origin as usize] {
                *v |= 4;
            }
        }
    }
    let paired = mask
        .into_iter()
        .enumerate()
        .filter(|(_, flag)| *flag == 7)
        .map(|(i, _)| (audio.channels[0][i], audio.channels[1][i]));
    correlation(paired).is_some_and(|r| r < 0.5)
}

// Conservative rejection checks, not a substitute for the model policy.
// Require 100 ms above PCM16 silence. Use absolute Pearson correlation so
// changing gain, polarity or DC cannot turn a duplicate into a second voice.
fn correlation(samples: impl Iterator<Item = (f32, f32)>) -> Option<f64> {
    let mut n = 0.;
    let (mut x, mut y, mut xx, mut yy, mut xy) = (0., 0., 0., 0., 0.);
    for (a, b) in samples {
        let u = f64::from(a);
        let v = f64::from(b);
        x += u;
        y += v;
        xx += u * u;
        yy += v * v;
        xy += u * v;
        n += 1.;
    }
    if n < 1600. {
        return None;
    }
    let x_var = xx / n - (x / n).powi(2);
    let y_var = yy / n - (y / n).powi(2);
    let cov = xy / n - x * y / (n * n);
    let floor = (1.0_f64 / 32768.).powi(2);
    (x_var > floor && y_var > floor).then(|| cov.abs() / (x_var * y_var).sqrt())
}
