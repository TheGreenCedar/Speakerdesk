//! Reconcile anonymous speakers independently on each capture source.
//! Work on a copy. Superseded or uncertain results leave the live snapshot intact.
use super::{RATE, activity_regions, single_speaker, speaker_label};
use crate::{
    audio::RecordingReader,
    document::{Document, Job, JobKind, Segment},
    error::ChildError,
    models::Models,
    people::is_unassigned_speaker_label,
    timing,
    voice::meeting,
};
use serde_json::{Value, json};
use std::{
    borrow::Borrow,
    collections::{BTreeMap, BTreeSet},
};

fn borrowed(value: &Value) -> bool {
    match value {
        Value::Object(fields) => {
            fields.contains_key("context_evidence") || fields.values().any(borrowed)
        }
        Value::Array(items) => items.iter().any(borrowed),
        _ => false,
    }
}

fn editable(row: &Segment) -> bool {
    row.canonical_utterance_id.as_deref() == Some(&row.id)
        && row.rest.get("stream_generation").and_then(Value::as_u64) == Some(0)
        && row.rest.get("deleted") != Some(&Value::Bool(true))
        && !row.rest.contains_key("canonical_unresolved")
        && row.protected_fields.as_ref().is_none_or(Vec::is_empty)
        && row.separation.is_none()
        && row.separation_candidate.is_none()
        && row.retry_candidate.is_none()
        && row.review_resolution.is_none()
        && !row.language_detection.as_ref().is_some_and(borrowed)
}

fn candidate(job: &Job) -> Option<&Document> {
    let doc = job.document.as_ref()?;
    (job.kind == JobKind::Meeting
        && meeting::crowded(doc.speakers.len())
        && job
            .extra
            .get("live_stream_generation")
            .is_none_or(|value| value == 0)
        && ![
            "speaker_assignments",
            "voice_checks",
            "voice_suggestions",
            "dismissed_identity_suggestions",
            "capture_repaired_from_sample",
        ]
        .iter()
        .any(|key| job.extra.contains_key(*key))
        && doc.provenance.as_ref()?["mode"] == "live_phrase_windows"
        && doc.edited_at.is_none()
        && doc
            .speakers
            .iter()
            .all(|(id, label)| !single_speaker(id) || is_unassigned_speaker_label(label))
        && doc.segments.iter().all(|row| {
            let state = row.rest.get("canonical_state").and_then(Value::as_str);
            (state == Some("sealed") || (state == Some("open") && job.status != "ready"))
                && editable(row)
        }))
    .then_some(doc)
}

// A bound recording must use its own capture file, even when only one of
// the two inputs has speech. Never run this pass against mixed playback.
struct Source<'a> {
    input: &'a str,
    first: &'a Segment,
    bound: bool,
}

impl<'a> Source<'a> {
    fn find(job: &'a Job, doc: &'a Document, input: &'a str) -> Option<Self> {
        let sources = job.extra.get("sources")?.as_array()?;
        if !sources.iter().any(|id| id == input) {
            return None;
        }
        let bound = job.extra.contains_key("capture_source_catalog");
        let input = if bound && input == "microphone" {
            "microphone_clean"
        } else {
            input
        };
        let first = if bound {
            doc.segments.iter().find(|row| {
                row.capture_source
                    .as_ref()
                    .is_some_and(|binding| binding["source_id"] == input)
            })?
        } else {
            if sources.len() != 1 || doc.segments.iter().any(|row| row.capture_source.is_some()) {
                return None;
            }
            doc.segments.first()?
        };
        if bound
            && doc.segments.iter().any(|row| {
                row.capture_source.as_ref().is_none_or(|binding| {
                    !matches!(
                        binding["source_id"].as_str(),
                        Some("microphone_clean" | "system")
                    ) || (binding["source_id"] == input
                        && row.capture_source != first.capture_source)
                })
            })
        {
            return None;
        }
        let source = Self {
            input,
            first,
            bound,
        };
        let count = doc.speakers.keys().filter(|id| source.owns(id)).count();
        meeting::crowded(count).then_some(source)
    }

    fn owns(&self, id: &str) -> bool {
        let offset = if self.bound && self.input == "system" {
            32
        } else {
            0
        };
        id.strip_prefix("speaker_")
            .and_then(|s| s.parse::<usize>().ok())
            .is_some_and(|n| (offset..offset + meeting::MAX_TRACKS).contains(&n))
    }

    fn global(&self, id: &str) -> Option<String> {
        if self.bound {
            super::speaker_id(self.input, id).ok()
        } else {
            Some(id.into())
        }
    }
}

/// Only the serial recording worker owns this state. The final pass can
/// reconstruct it from source PCM; no reusable embedding is ever stored.
#[derive(Default)]
pub struct SpeakerTracker {
    sources: BTreeMap<String, Option<meeting::Linker>>,
}

impl SpeakerTracker {
    /// Consume at most one fully observed window between live work items.
    /// The caller checks the snapshot again before publishing a revision.
    pub fn step<M: Models + ?Sized, R: Borrow<RecordingReader>>(
        &mut self,
        models: &M,
        job: &Job,
        mut open: impl FnMut(&Segment) -> Option<R>,
    ) -> Result<(bool, Option<Document>), ChildError> {
        if !matches!(job.status.as_str(), "recording" | "paused" | "ready") {
            return Ok((false, None));
        }
        let Some(doc) = candidate(job) else {
            return Ok((false, None));
        };
        let finished = job.status == "ready";
        let Some(samples) = job
            .duration
            .map(super::round_samples)
            .and_then(|s| u32::try_from(s).ok())
        else {
            return Ok((false, None));
        };
        for input in ["microphone", "system"] {
            let Some(source) = Source::find(job, doc, input) else {
                continue;
            };
            let state = self
                .sources
                .entry(input.into())
                .or_insert_with(|| Some(meeting::Linker::default()));
            let Some(linker) = state else { continue };
            let samples64 = i64::from(samples);
            if linker.through >= samples64 || (!finished && linker.next_endpoint() > samples64) {
                continue;
            }
            let Some(file) = open(source.first) else {
                continue;
            };
            let reader = file.borrow();
            if finished && reader.import_samples().ok() != Some(samples) {
                continue;
            }
            let result = linker.process(models, samples64, finished, |a, b| {
                reader
                    .read_samples(a as u32, b as u32, samples)
                    .map_err(|e| ChildError::failed(e.to_string(), false))
            });
            match result {
                Ok(true) => {}
                Err(e) if e.is_lifecycle_failure() => return Err(e),
                _ => {
                    *state = None;
                    continue;
                }
            }
            if linker.qualified() {
                linker
                    .linked
                    .turns
                    .sort_by(|a, b| a.start.total_cmp(&b.start));
                if let Some(next) = apply(doc, &source, linker) {
                    return Ok((true, Some(next)));
                }
            }
            if !finished {
                return Ok((true, None));
            }
        }
        Ok((false, None))
    }

    pub fn finish<M: Models + ?Sized, R: Borrow<RecordingReader>>(
        models: &M,
        job: &Job,
        mut open: impl FnMut(&Segment) -> Option<R>,
    ) -> Result<Option<Document>, ChildError> {
        if job.status != "ready" {
            return Ok(None);
        }
        let mut tracker = Self::default();
        let mut snapshot = job.clone();
        let mut updated = false;
        while let (_, Some(document)) = tracker.step(models, &snapshot, &mut open)? {
            snapshot.document = Some(document);
            updated = true;
        }
        Ok(if updated { snapshot.document } else { None })
    }
}

/// An unbound reader is safe only for ordinary, single-source recordings.
pub fn finish_speaker_tracks<M: Models + ?Sized>(
    models: &M,
    reader: &RecordingReader,
    job: &Job,
) -> Result<Option<Document>, ChildError> {
    SpeakerTracker::finish(models, job, |row| {
        row.capture_source.is_none().then_some(reader)
    })
}

fn apply(doc: &Document, source: &Source<'_>, linker: &meeting::Linker) -> Option<Document> {
    let linked = &linker.linked;
    let mut changed = false;
    let mut tracks = BTreeSet::new();
    let mut number = doc.speakers.keys().filter(|id| single_speaker(id)).count() + 1;
    let mut next = doc.clone();

    for row in &mut next.segments {
        if row.capture_source != source.first.capture_source {
            continue;
        }
        let start = row.rest.get("start_sample")?.as_i64()?;
        let end = row.rest.get("end_sample")?.as_i64()?;
        if end > linker.through || row.rest.get("canonical_state")?.as_str()? != "sealed" {
            continue;
        }
        let old: timing::SpeakerActivity =
            serde_json::from_value(row.speaker_activity.clone()?).ok()?;
        let observed = old.observed_end_sample?;
        if start < 0
            || observed < start
            || observed > end
            || old.audio_revision != row.audio_revision?
            || old.regions.iter().any(|r| r.speakers.len() > 1)
        {
            return None;
        }
        let lo = linked
            .turns
            .partition_point(|t| super::round_samples(t.start) < start - 28 * RATE);
        let hi = linked
            .turns
            .partition_point(|t| super::round_samples(t.start) < observed);
        let mut regions = activity_regions(&linked.turns[lo..hi], start, observed);
        for region in &mut regions {
            for id in &mut region.speakers {
                *id = source.global(id)?;
            }
        }
        if regions.iter().any(|r| r.speakers.len() > 1) {
            return None;
        }
        let owners: BTreeSet<_> = regions
            .iter()
            .flat_map(|r| r.speakers.iter().cloned())
            .collect();
        // A sub-two-second fragment cannot establish a voice. Keep the
        // original channel in history and leave it unnamed. Losing a full
        // observation instead invalidates the proposed meeting tracks.
        if owners.is_empty()
            && single_speaker(&row.speaker)
            && old
                .regions
                .iter()
                .filter(|region| region.speakers.as_slice() == std::slice::from_ref(&row.speaker))
                .map(|region| region.end_sample - region.start_sample)
                .sum::<i64>()
                >= meeting::MIN_SOLO as i64
        {
            return None;
        }
        tracks.extend(owners.iter().cloned());
        if row.rest.contains_key("initial_speaker_activity") {
            if old.regions != regions {
                return None;
            }
            continue;
        }
        changed = true;
        row.speaker = match owners.len() {
            0 => "unassigned".into(),
            1 => owners.first()?.clone(),
            _ => "multiple_speakers".into(),
        };
        for id in owners.iter().chain([&row.speaker]) {
            next.speakers.entry(id.clone()).or_insert_with(|| {
                if single_speaker(id) {
                    while doc
                        .speakers
                        .values()
                        .any(|v| v == &format!("Speaker {number}"))
                    {
                        number += 1;
                    }
                    let label = format!("Speaker {number}");
                    number += 1;
                    label
                } else {
                    speaker_label(id)
                }
            });
        }
        row.machine_revision = Some(row.machine_revision?.checked_add(1)?);
        row.rest.insert(
            "initial_speaker_activity".into(),
            row.speaker_activity.take()?,
        );
        row.rest.insert("speaker_candidates".into(), json!(owners));
        row.rest
            .insert("source_speaker_candidates".into(), json!(owners));
        let activity = timing::SpeakerActivity { regions, ..old };
        row.speaker_activity =
            Some(serde_json::from_str(&timing::activity_json(Some(&activity))).ok()?);
        let timed = row.reading_turn_provenance.take().is_some();
        row.reading_turns = None;
        if let Some(alignment) = row.rest.get("reading_alignment").cloned() {
            crate::alignment::attach(row, alignment);
        }
        // Preserve existing word-level attribution. An untimed passage
        // can carry several acoustic tracks, just like the original live
        // projection, but they never identify individual words on their own.
        if timed && row.reading_turn_provenance.is_none() {
            return None;
        }
    }
    if !changed || tracks.len() <= crate::limits::SPEAKER_TRACK_LIMIT {
        return None;
    }
    next.diarization.retain(|v| v["source"] != source.input);
    for mut observation in linked.evidence.iter().cloned() {
        observation["source"] = json!(source.input);
        observation["stream_generation"] = json!(0);
        observation["speaker"] = json!(source.global(observation["speaker"].as_str()?)?);
        next.diarization.push(observation);
    }
    Some(next)
}
