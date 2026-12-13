//! Saved-passage candidates. Separation estimates audio; it never identifies a person.
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    document::{Job, Segment},
    error::ApiError,
    live,
    memo::sha256_hex,
};

pub const MODEL: &str = "mossformer2-16k@407cb030cd66340918ebb6c8cc63b18f8592cdbe";
pub const THREE_MODEL: &str =
    "alibabasglab/mossformer2-wsj0mix-3spk@692a242d7e83aa8fc63c6a4b18153335a465cc1c";
pub fn model_for(count: usize) -> Option<&'static str> {
    match count {
        2 => Some(MODEL),
        3 => Some(THREE_MODEL),
        _ => None,
    }
}
pub const MAX_SAMPLES: usize = (crate::limits::PASSAGE_RETRY_MAX_SECONDS * 16000.) as usize;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Voice {
    pub episode_id: String,
    pub original_id: String,
    pub channel: u8,
    pub origin_sample: u64,
    pub length_samples: u64,
    pub model: String,
}

impl Voice {
    pub fn label(&self) -> &'static str {
        match self.channel {
            0 => "Voice A",
            1 => "Voice B",
            2 => "Voice C",
            _ => "Unknown voice",
        }
    }
    pub fn contains(&self, segment: &Segment) -> bool {
        let Some(end_sample) = self.origin_sample.checked_add(self.length_samples) else {
            return false;
        };
        let start = (segment.start * 16000.).round_ties_even();
        let end = (segment.end * 16000.).round_ties_even();
        start >= self.origin_sample as f64 && end <= end_sample as f64 && end > start
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateVoice {
    pub text: String,
    pub language: String,
    pub review: bool,
    pub transcription_review: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: String,
    pub source_key: String,
    pub original: Box<Segment>,
    pub voices: Vec<CandidateVoice>,
    pub model: String,
    #[serde(default)]
    pub speech_ranges: Vec<Vec<(usize, usize)>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct History {
    pub original: Box<Segment>,
    pub accepted: Vec<Segment>,
}

pub fn sample_bounds(segment: &Segment) -> Result<(u64, u64), ApiError> {
    if !segment.start.is_finite()
        || !segment.end.is_finite()
        || segment.start < 0.
        || segment.end <= segment.start
        || segment.end - segment.start > crate::limits::PASSAGE_RETRY_MAX_SECONDS
    {
        return Err(ApiError::new(
            400,
            "Separate a passage within the supported recording window.",
        ));
    }
    let start = (segment.start * 16000.).round_ties_even() as u64;
    let end = (segment.end * 16000.).round_ties_even() as u64;
    if end.saturating_sub(start) < 16 || end - start > MAX_SAMPLES as u64 {
        return Err(ApiError::new(
            400,
            "The selected audio window is unavailable.",
        ));
    }
    Ok((start, end))
}

/// The count must be observed at the same instant. Only an explicit user
/// request can override a missed overlap. Never use that override to name people.
pub fn eligible(job: &Job, segment: &Segment) -> Result<&'static str, ApiError> {
    select_model(job, segment, false)
}

pub fn select_model(
    job: &Job,
    segment: &Segment,
    ask_three: bool,
) -> Result<&'static str, ApiError> {
    if job.status != "ready" {
        return Err(ApiError::new(
            409,
            "Separate an original passage after the recording is ready.",
        ));
    }
    if segment.separation.is_some() || segment.rest.get("deleted") == Some(&Value::Bool(true)) {
        return Err(ApiError::new(409, "Separate an original passage."));
    }
    let (start, end) = sample_bounds(segment)?;
    let mut tracks = BTreeSet::new();
    let mut peak = 0;
    if let Some(raw) = segment.speaker_activity.as_ref() {
        let activity: crate::voice::SpeakerActivity = serde_json::from_value(raw.clone())
            .map_err(|_| ApiError::new(409, "The passage’s audio observations are invalid."))?;
        if Some(activity.audio_revision) != segment.audio_revision
            || activity.observed_end_sample < end as i64
        {
            return Err(ApiError::new(
                409,
                "The passage's audio observations are stale.",
            ));
        }
        for region in activity.regions {
            if region.end_sample <= start as i64 || region.start_sample >= end as i64 {
                continue;
            }
            let speakers: BTreeSet<_> = region.speakers.iter().collect();
            if region.start_sample < 0
                || region.end_sample <= region.start_sample
                || speakers.len() != region.speakers.len()
            {
                return Err(ApiError::new(
                    409,
                    "The passage's audio observations are invalid.",
                ));
            }
            peak = peak.max(speakers.len());
            tracks.extend(region.speakers);
        }
    }
    let model = if ask_three && tracks.len() <= 3 {
        THREE_MODEL
    } else if !ask_three
        && peak == tracks.len()
        && let Some(model) = model_for(peak)
    {
        model
    } else {
        return Err(ApiError::new(
            409,
            "Choose a passage where two or three voices overlap.",
        ));
    };
    if job
        .extra
        .get("language_history")
        .and_then(Value::as_array)
        .is_some_and(|history| {
            history.iter().any(|epoch| {
                epoch["start_sample"]
                    .as_u64()
                    .is_some_and(|at| at > start && at < end)
            })
        })
    {
        return Err(ApiError::new(
            409,
            "Choose a passage inside one language setting.",
        ));
    }
    Ok(model)
}

/// Only source and language epochs covering this passage affect its result.
pub fn source_key(job: &Job, segment: &Segment) -> String {
    let end = (segment.end * 16000.).round_ties_even() as u64;
    let epochs: Vec<_> = job
        .extra
        .get("language_history")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|epoch| epoch["start_sample"].as_u64().unwrap_or(0) < end)
        .collect();
    let source = json!({"job":job.id,"source_file":job.source_file,
        "legacy_media_root":job.extra.get("legacy_media_root"),"audio_revision":job.extra.get("audio_revision"),
        "capture_source_catalog":job.extra.get("capture_source_catalog"),"sources":job.extra.get("sources"),
        "language":if epochs.is_empty(){Some(job.language.as_str())}else{None},"epochs":epochs,
        "passage":live::segment_version(segment),"activity":segment.speaker_activity,"separation":segment.separation});
    sha256_hex(&serde_json::to_vec(&source).expect("source serializes"))
}

pub fn fresh(job: &Job, candidate: &Candidate) -> bool {
    job.status == "ready"
        && job
            .document
            .as_ref()
            .and_then(|d| d.segments.iter().find(|s| s.id == candidate.original.id))
            .is_some_and(|segment| source_key(job, segment) == candidate.source_key)
}

pub fn accept(
    job: &mut Job,
    passage_id: &str,
    candidate_id: &str,
) -> Result<Vec<Segment>, ApiError> {
    let candidate = job
        .document
        .as_ref()
        .and_then(|d| d.segments.iter().find(|s| s.id == passage_id))
        .and_then(|s| s.separation_candidate.as_deref())
        .filter(|c| c.id == candidate_id)
        .cloned()
        .ok_or_else(|| ApiError::new(409, "This separation candidate is no longer available."))?;
    if model_for(candidate.voices.len()) != Some(candidate.model.as_str())
        || !fresh(job, &candidate)
    {
        return Err(ApiError::new(
            409,
            "The passage changed. Separate its current words and audio again.",
        ));
    }
    if candidate.voices.iter().any(|voice| {
        voice.text.trim().is_empty() || !crate::languages::is_supported(&voice.language)
    }) {
        return Err(ApiError::new(
            409,
            "Each voice needs a transcript before replacing the original.",
        ));
    }
    let (origin, end) = sample_bounds(&candidate.original)?;
    let rows: Vec<Segment> = candidate
        .voices
        .iter()
        .enumerate()
        .map(|(channel, voice)| {
            let mut row = (*candidate.original).clone();
            row.id = format!("{}-{}", candidate.id, channel);
            row.start = origin as f64 / 16000.;
            row.end = end as f64 / 16000.;
            row.text = voice.text.clone();
            row.speaker = "unassigned".into();
            row.language = Some(voice.language.clone());
            row.language_detection = None;
            row.transcription_review = voice.transcription_review.clone();
            row.review = Some(voice.review);
            row.review_resolution = None;
            row.protected_fields = None;
            row.machine_revision = Some(0);
            row.refinement_state = Some("separated".into());
            row.canonical_utterance_id = None;
            row.speaker_activity = None;
            row.capture_source = None;
            row.acoustic_evidence = None;
            row.retry_candidate = None;
            row.separation_candidate = None;
            crate::edit::clear_alignment_bundle(&mut row);
            row.rest.clear();
            row.rest.insert("voice_eligible".into(), json!(false));
            row.separation = Some(Voice {
                episode_id: candidate.id.clone(),
                original_id: passage_id.into(),
                channel: channel as u8,
                origin_sample: origin,
                length_samples: end - origin,
                model: candidate.model.clone(),
            });
            row
        })
        .collect();
    let document = job.document.as_mut().expect("candidate document");
    document
        .speakers
        .entry("unassigned".into())
        .or_insert_with(|| "Unassigned".into());
    let index = document
        .segments
        .iter()
        .position(|s| s.id == passage_id)
        .expect("candidate passage");
    document.segments.splice(index..=index, rows.clone());
    let history = History {
        original: candidate.original,
        accepted: rows.clone(),
    };
    job.extra
        .entry("separation_history")
        .or_insert_with(|| json!({}))[&candidate.id] =
        serde_json::to_value(history).expect("history serializes");
    Ok(rows)
}

pub fn voice_check_key(episode_id: &str, channel: usize) -> String {
    format!("separated_{episode_id}_{channel}")
}

pub fn restore(job: &mut Job, episode_id: &str) -> Result<(), ApiError> {
    let history: History = job
        .extra
        .get("separation_history")
        .and_then(|h| h.get(episode_id))
        .and_then(|h| serde_json::from_value(h.clone()).ok())
        .ok_or_else(|| ApiError::new(404, "The original passage is unavailable."))?;
    let document = job
        .document
        .as_mut()
        .ok_or_else(|| ApiError::new(404, "Transcript unavailable."))?;
    let positions: Vec<_> = document
        .segments
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.separation
                .as_ref()
                .is_some_and(|v| v.episode_id == episode_id)
        })
        .map(|(i, _)| i)
        .collect();
    if !(2..=3).contains(&positions.len())
        || positions.len() != history.accepted.len()
        || positions.windows(2).any(|w| w[1] != w[0] + 1)
        || history
            .accepted
            .iter()
            .zip(&positions)
            .any(|(prior, index)| {
                live::segment_version(prior) != live::segment_version(&document.segments[*index])
            })
    {
        return Err(ApiError::new(
            409,
            "A separated passage was edited. Copy from the original instead of replacing those edits.",
        ));
    }
    document.segments.splice(
        positions[0]..=positions[positions.len() - 1],
        [*history.original],
    );
    // A later split can reuse an earlier split's automatically created track.
    // Drop it only when its last passage goes away, in either undo order.
    if let Some(assignments) = job
        .extra
        .get_mut("speaker_assignments")
        .and_then(Value::as_object_mut)
    {
        for row in &history.accepted {
            let track = &row.speaker;
            let Some(assignment) = assignments.get(track) else {
                continue;
            };
            let Some(origin) = assignment["evidence"]["separation_episode"].as_str() else {
                continue;
            };
            if assignment["source"] == "automatic_voice"
                && assignment["confirmed"] == false
                && (0..3).any(|channel| voice_check_key(origin, channel) == *track)
                && document
                    .speakers
                    .get(track)
                    .is_some_and(|name| assignment["name"] == *name)
                && !document.segments.iter().any(|s| s.speaker == *track)
            {
                document.speakers.remove(track);
                assignments.remove(track);
            }
        }
    }
    if let Some(checks) = job
        .extra
        .get_mut("voice_checks")
        .and_then(Value::as_object_mut)
    {
        checks.retain(|track, check| {
            let Some(origin) = check["separation_episode"].as_str() else {
                return true;
            };
            check["manual"] != false
                || check["id"] != origin
                || document.speakers.contains_key(track)
                || (origin != episode_id && !history.accepted.iter().any(|s| s.speaker == *track))
        });
    }
    Ok(())
}

pub fn validate_bounds(segment: &Segment) -> Result<(), ApiError> {
    if segment
        .separation
        .as_ref()
        .is_some_and(|voice| !voice.contains(segment))
    {
        return Err(ApiError::new(
            400,
            "A separated voice must stay inside its original passage.",
        ));
    }
    Ok(())
}

/// Quantize once before speech admission so saved playback and retry use the same audio.
pub fn run<M: crate::models::Models + ?Sized>(
    models: &M,
    pcm: &[f32],
    language: &str,
) -> Result<(crate::ipc::SeparatedAudio, [CandidateVoice; 2]), crate::error::ChildError> {
    let (audio, voices, _) = run_with_evidence(models, pcm, language)?;
    Ok((audio, voices))
}

pub type SeparatedVoices<const N: usize = 2> = (
    crate::ipc::SeparatedAudio<N>,
    [CandidateVoice; N],
    [Vec<(usize, usize)>; N],
);

pub fn run_with_evidence<M: crate::models::Models + ?Sized>(
    models: &M,
    pcm: &[f32],
    language: &str,
) -> Result<SeparatedVoices, crate::error::ChildError> {
    transcribe_tracks(models, models.separate(pcm)?, pcm.len(), language)
}

pub fn transcribe_tracks<M: crate::models::Models + ?Sized, const N: usize>(
    models: &M,
    audio: crate::ipc::SeparatedAudio<N>,
    samples: usize,
    language: &str,
) -> Result<SeparatedVoices<N>, crate::error::ChildError> {
    let audio = prepare_audio(audio, samples)?;
    let mut voices = Vec::with_capacity(N);
    let mut ranges = std::array::from_fn(|_| Vec::new());
    for (channel, range) in audio.channels.iter().zip(&mut ranges) {
        let (voice, regions) = decode_voice_with_evidence(models, channel, language)?;
        voices.push(voice);
        *range = regions;
    }
    Ok((
        audio,
        voices.try_into().expect("one transcript per channel"),
        ranges,
    ))
}

/// Quantize once so playback and decoding use the same samples.
pub fn prepare_audio<const N: usize>(
    mut audio: crate::ipc::SeparatedAudio<N>,
    samples: usize,
) -> Result<crate::ipc::SeparatedAudio<N>, crate::error::ChildError> {
    audio.validate(samples)?;
    let peak = audio
        .channels
        .iter()
        .flatten()
        .map(|s| s.abs())
        .fold(1_f32, f32::max);
    for channel in &mut audio.channels {
        for sample in channel.iter_mut() {
            *sample /= peak;
        }
        let bytes = crate::audio::pcm16_bytes(channel)
            .map_err(|e| crate::error::ChildError::failed(e.to_string(), false))?;
        for (sample, bytes) in channel.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *sample = i16::from_le_bytes(*bytes) as f32 / 32768.;
        }
    }
    Ok(audio)
}

/// One bounded generated voice retains ordinary speech admission and Auto routing.
pub fn decode_voice<M: crate::models::Models + ?Sized>(
    models: &M,
    channel: &[f32],
    language: &str,
) -> Result<CandidateVoice, crate::error::ChildError> {
    decode_voice_with_evidence(models, channel, language).map(|(voice, _)| voice)
}

/// Speech-supported query bounds from the same generated PCM admission as ASR.
pub fn decode_voice_with_evidence<M: crate::models::Models + ?Sized>(
    models: &M,
    channel: &[f32],
    language: &str,
) -> Result<(CandidateVoice, Vec<(usize, usize)>), crate::error::ChildError> {
    let result = crate::import::single_voice_passage(models, channel, language).map_err(|e| {
        e.child
            .unwrap_or_else(|| crate::error::ChildError::failed(e.message, false))
    })?;
    let mut ranges = result
        .retry_parts
        .iter()
        .flat_map(|part| {
            part["acoustic_evidence"]["speech_regions"]
                .as_array()
                .into_iter()
                .flatten()
        })
        .filter_map(|range| {
            let start = usize::try_from(range["start_sample"].as_u64()?).ok()?;
            let end = usize::try_from(range["end_sample"].as_u64()?).ok()?;
            (start < end && end <= channel.len()).then_some((start, end))
        })
        .collect::<Vec<_>>();
    ranges.sort_unstable();
    let mut regions: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = regions.last_mut().filter(|last| start <= last.1) {
            last.1 = last.1.max(end);
        } else {
            regions.push((start, end));
        }
    }
    Ok((
        CandidateVoice {
            text: result.text,
            language: result.language,
            review: result.review,
            transcription_review: result.transcription_review,
        },
        regions,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn job() -> Job {
        serde_json::from_value(json!({"id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","name":"mix","status":"ready","language":"en","duration":2.,"created":0.,"updated":0.,"document":{"speakers":{},"segments":[{"id":"p","start":0.,"end":2.,"speaker":"overlap","text":"mixed words","audio_revision":0,"speaker_activity":{"audio_revision":0,"observed_end_sample":32000,"regions":[{"start_sample":0,"end_sample":32000,"speakers":["speaker_0","speaker_1"]}]}}]}})).unwrap()
    }
    #[test]
    fn completed_capture_overlap_waits_for_stop() {
        let mut job = job();
        job.status = "recording".into();
        let row = &mut job.document.as_mut().unwrap().segments[0];
        row.canonical_utterance_id = Some(row.id.clone());
        row.rest.insert("canonical_state".into(), json!("sealed"));
        assert!(
            eligible(&job, &job.document.as_ref().unwrap().segments[0]).is_err(),
            "manual routes remain saved-only"
        );
        job.status = "ready".into();
        assert!(eligible(&job, &job.document.as_ref().unwrap().segments[0]).is_ok());
    }
    #[test]
    fn automatic_requires_all_selected_tracks_to_overlap() {
        let mut job = job();
        assert!(eligible(&job, &job.document.as_ref().unwrap().segments[0]).is_ok());
        for regions in [
            json!([{"start_sample":0,"end_sample":16000,"speakers":["speaker_0"]},{"start_sample":16000,"end_sample":32000,"speakers":["speaker_1"]}]),
            json!([{"start_sample":0,"end_sample":16000,"speakers":["speaker_0","speaker_1"]},{"start_sample":16000,"end_sample":32000,"speakers":["speaker_2"]}]),
        ] {
            job.document.as_mut().unwrap().segments[0]
                .speaker_activity
                .as_mut()
                .unwrap()["regions"] = regions;
            assert!(eligible(&job, &job.document.as_ref().unwrap().segments[0]).is_err());
        }
    }
    #[test]
    fn candidates_preserve_words_and_acceptance_and_restore_protect_edits() {
        let mut job = job();
        let original = job.document.as_ref().unwrap().segments[0].clone();
        let candidate = Candidate {
            speech_ranges: Default::default(),
            id: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into(),
            source_key: source_key(&job, &original),
            original: Box::new(original.clone()),
            model: MODEL.into(),
            voices: (0..2)
                .map(|i| CandidateVoice {
                    text: format!("voice {i}"),
                    language: "en".into(),
                    review: false,
                    transcription_review: None,
                })
                .collect(),
        };
        job.document.as_mut().unwrap().segments[0].separation_candidate =
            Some(Box::new(candidate.clone()));
        assert_eq!(
            job.document.as_ref().unwrap().segments[0].text,
            "mixed words"
        );
        let serialized = serde_json::to_value(&job).unwrap();
        job = serde_json::from_value(serialized).unwrap();
        let pair = accept(&mut job, "p", &candidate.id).unwrap();
        assert_eq!(pair[0].speaker, "unassigned");
        assert_eq!(pair[1].start, pair[0].start);
        assert!(pair.iter().all(|s| s.reading_turns.is_none()));
        job.document.as_mut().unwrap().segments[1].text = "protected correction".into();
        assert!(restore(&mut job, &candidate.id).is_err());
        job.document.as_mut().unwrap().segments[1] = pair[1].clone();
        restore(&mut job, &candidate.id).unwrap();
        assert_eq!(job.document.as_ref().unwrap().segments, [original]);
    }
}
