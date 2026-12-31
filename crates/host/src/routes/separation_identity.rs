//! Separated estimates compare with existing solo audio and consented profiles.
//! The recording owner calls one crop per step; no store lock spans inference.
use super::{ApplicationModels, CancellationToken, Path, SqliteJobStore, audio};
use serde_json::{Value, json};
use speakerdesk_core::{
    document::{Job, Segment},
    error::{ChildError, StoreError},
    ipc::SeparatedAudio,
    people::{EXPLICIT_REMEMBER_VOICE, People},
    separation,
    voice::{
        self, RecognitionMeeting, VoiceClip, VoiceProfile,
        separation::{Match, Policy, Reference, Target},
    },
};

mod automatic;
pub(crate) use automatic::{RejectionReason, VerifiedPair, check_usable, replaceable};

pub(crate) struct Snapshot {
    generation: Option<String>,
    tracks_only: bool,
    enabled: bool,
    policy: Option<Policy>,
    profiles: Vec<VoiceProfile>,
    people: People,
}
impl Snapshot {
    /// Automatic publication uses temporary meeting evidence only. Do not
    /// even read the People or profiles tables for this comparison.
    pub(crate) fn automatic(
        store: &SqliteJobStore,
        models: &dyn ApplicationModels,
    ) -> Result<Self, StoreError> {
        Ok(Self {
            generation: store.preference("voice_recognition_generation")?,
            tracks_only: true,
            enabled: store.preference("voice_recognition")?.as_deref() != Some("false"),
            policy: models.automatic_track_policy(),
            profiles: Vec::new(),
            people: People::default(),
        })
    }

    pub(crate) fn load(
        store: &SqliteJobStore,
        models: &dyn ApplicationModels,
        separator: &str,
    ) -> Result<Self, StoreError> {
        let Some(policy) = models.separated_voice_policy(separator) else {
            return Self::automatic(store, models);
        };
        let profiles = store
            .voice_profiles()?
            .into_values()
            .filter_map(|value| serde_json::from_value::<VoiceProfile>(value).ok())
            .filter(|profile| {
                profile.model == policy.calibration.model
                    && profile.consent == EXPLICIT_REMEMBER_VOICE
            })
            .collect();
        Ok(Self {
            generation: store.preference("voice_recognition_generation")?,
            enabled: store.preference("voice_recognition")?.as_deref() != Some("false"),
            tracks_only: false,
            policy: Some(policy),
            profiles,
            people: store.people()?,
        })
    }
}

struct SoloReference {
    reference: Reference,
    clips: Vec<VoiceClip>,
    vectors: Vec<Vec<f64>>,
}

/// Owned by one serial separation pass. Reuse only clean solo observations.
/// Never retain profiles, generated channels, or a decision about a person.
#[derive(Default)]
pub(super) struct SoloVectors {
    model: Option<voice::VoiceModel>,
    generation: Option<String>,
    clips: std::collections::HashMap<(String, u64, u64), (String, Vec<f64>)>,
}

pub(crate) struct Identity<const N: usize = 2> {
    generation: Option<String>,
    original: Job,
    source: Segment,
    episode: String,
    policy: Policy,
    tracks_only: bool,
    profiles: Vec<VoiceProfile>,
    solo: Vec<SoloReference>,
    pub(super) vectors: SoloVectors,
    query_ranges: [Option<(usize, usize)>; N],
    queries: [Vec<Vec<f64>>; N],
    query_attempts: [usize; N],
    failed_channels: [bool; N],
    failed_reference: bool,
    finished: bool,
}

fn meeting(job: &Job, source: Option<&Segment>) -> Option<RecognitionMeeting> {
    let document = job.document.as_ref()?;
    let segments = document
        .segments
        .iter()
        // Filter before clip selection. Bad early rows must not hide clean
        // solo clips later in the recording.
        .filter(|row| {
            source.is_none_or(|source| {
                row.capture_source == source.capture_source
                    && (row.end <= source.start || row.start >= source.end)
                    && row.rest.get("deleted") != Some(&Value::Bool(true))
                    && !row
                        .protected_fields
                        .iter()
                        .flatten()
                        .any(|f| matches!(f.as_str(), "start" | "end" | "speaker" | "deleted"))
                    && (row.canonical_utterance_id.is_some() || row.speaker_activity.is_none())
            })
        })
        .map(|row| serde_json::from_value(serde_json::to_value(row).ok()?).ok())
        .collect::<Option<Vec<_>>>()?;
    let mut meeting = RecognitionMeeting::local(job.id.as_str(), segments);
    meeting.speakers = document.speakers.clone();
    meeting.provenance_kind = document
        .provenance
        .as_ref()?
        .get("kind")?
        .as_str()
        .map(str::to_owned);
    Some(meeting)
}

fn assignment<'a>(job: &'a Job, track: &str) -> Option<&'a Value> {
    job.extra
        .get("speaker_assignments")
        .and_then(|v| v.get(track))
        .filter(|v| !v.is_null())
}

impl<const N: usize> Identity<N> {
    pub(crate) fn begin(
        models: &dyn ApplicationModels,
        store: &mut SqliteJobStore,
        original: &Job,
        source: &Segment,
        episode: &str,
        audio: &SeparatedAudio<N>,
        speech_ranges: &[Vec<(usize, usize)>; N],
    ) -> Result<Option<Self>, StoreError> {
        let accepted = original
            .extra
            .get("separation_history")
            .and_then(|h| h.get(episode))
            .and_then(|h| serde_json::from_value::<separation::History>(h.clone()).ok());
        if accepted.as_ref().is_none_or(|history| {
            history.accepted.len() != N
                || separation::source_key(original, &history.original)
                    != separation::source_key(original, source)
                || history.accepted.iter().any(|prior| {
                    original
                        .document
                        .as_ref()
                        .and_then(|d| d.segments.iter().find(|row| row.id == prior.id))
                        .is_none_or(|row| {
                            speakerdesk_core::live::segment_version(row)
                                != speakerdesk_core::live::segment_version(prior)
                        })
                })
        }) {
            return Ok(None);
        }
        let snapshot = Snapshot::load(store, models, &audio.model)?;
        let Some(mut state) =
            Self::plan(&snapshot, original, source, episode, audio, speech_ranges)
        else {
            return Ok(None);
        };
        for channel in 0..N {
            let key = state.check_key(channel);
            state
                .original
                .extra
                .entry("voice_checks")
                .or_insert_with(|| json!({}))[&key] = json!({
                "id":episode,"status":"checking","manual":false,
                "model":state.policy.calibration.model,"clips":[],"separation_episode":episode
            });
        }
        store.update_job(&original.id, |current| {
            if current
                .extra
                .get("separation_history")
                .and_then(|h| h.get(episode))
                .and_then(|h| serde_json::from_value::<separation::History>(h.clone()).ok())
                .is_some_and(|history| {
                    let row = &history.original;
                    separation::source_key(current, row) == separation::source_key(original, source)
                })
            {
                for channel in 0..N {
                    let key = state.check_key(channel);
                    current
                        .extra
                        .entry("voice_checks")
                        .or_insert_with(|| json!({}))[&key] =
                        state.original.extra["voice_checks"][&key].clone();
                }
            }
            Ok::<_, StoreError>(())
        })?;
        Ok(Some(state))
    }

    fn plan(
        snapshot: &Snapshot,
        original: &Job,
        source: &Segment,
        episode: &str,
        audio: &SeparatedAudio<N>,
        speech_ranges: &[Vec<(usize, usize)>; N],
    ) -> Option<Self> {
        Self::plan_checked(snapshot, original, source, episode, audio, speech_ranges).ok()
    }

    fn plan_checked(
        snapshot: &Snapshot,
        original: &Job,
        source: &Segment,
        episode: &str,
        audio: &SeparatedAudio<N>,
        speech_ranges: &[Vec<(usize, usize)>; N],
    ) -> Result<Self, RejectionReason> {
        let Some(policy) = snapshot.policy.as_ref() else {
            return Err(RejectionReason::PolicyUnavailable);
        };
        let minimum = policy.calibration.minimum_clips;
        let length = audio.channels[0].len();
        let source_length = separation::sample_bounds(source)
            .ok()
            .map(|(start, end)| (end - start) as usize);
        if !snapshot.enabled {
            return Err(RejectionReason::VoiceRecognitionDisabled);
        }
        if policy.separator_model != audio.model {
            return Err(RejectionReason::ModelMismatch);
        }
        if audio.validate(length).is_err() || source_length != Some(length) {
            return Err(RejectionReason::AudioLengthMismatch);
        }
        if length < 32000 {
            return Err(RejectionReason::TooShortForVerification);
        }
        let Some(activity) = source
            .speaker_activity
            .as_ref()
            .and_then(|v| serde_json::from_value::<voice::SpeakerActivity>(v.clone()).ok())
        else {
            return Err(RejectionReason::InvalidSpeakerActivity);
        };
        let tracks: std::collections::BTreeSet<_> = activity
            .regions
            .iter()
            .flat_map(|region| region.speakers.iter())
            .collect();
        if snapshot.tracks_only
            && (N != 2
                || tracks.len() != 2
                || tracks.iter().any(|track| {
                    track
                        .strip_prefix("speaker_")
                        .is_none_or(|id| id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()))
                }))
        {
            return Err(RejectionReason::InvalidSpeakerActivity);
        }
        let Some(meeting) = meeting(original, snapshot.tracks_only.then_some(source)) else {
            return Err(RejectionReason::InsufficientSoloReferences);
        };
        let mut solo = Vec::new();
        for track in tracks {
            if !meeting.speakers.contains_key(track) {
                continue;
            }
            let clips = voice::automatic_clips(&meeting, track, minimum);
            if clips.is_empty() {
                continue;
            }
            solo.push(SoloReference {
                reference: Reference {
                    target: Target::Track(track.clone()),
                    person_id: assignment(original, track)
                        .and_then(|a| a["person_id"].as_str())
                        .map(str::to_owned),
                    centroid: Vec::new(),
                },
                clips,
                vectors: Vec::new(),
            });
        }
        if solo.is_empty() && snapshot.profiles.is_empty() {
            return Err(RejectionReason::InsufficientSoloReferences);
        }
        let query_ranges = std::array::from_fn(|channel| {
            voice::separation::query_range(length, &speech_ranges[channel])
        });
        if query_ranges.iter().all(Option::is_none) {
            return Err(RejectionReason::MissingChannelSpeechRange);
        }
        if snapshot.tracks_only {
            let [a, b] = solo.as_slice() else {
                return Err(RejectionReason::InsufficientSoloReferences);
            };
            if query_ranges.iter().any(Option::is_none) {
                return Err(RejectionReason::MissingChannelSpeechRange);
            }
            if a.reference.person_id.is_some() && a.reference.person_id == b.reference.person_id {
                return Err(RejectionReason::SamePersonTracks);
            }
            if a.clips
                .iter()
                .any(|x| b.clips.iter().any(|y| x.start < y.end && y.start < x.end))
            {
                return Err(RejectionReason::OverlappingSoloReferences);
            }
            if !automatic::distinct_speech(source, &activity, speech_ranges, audio) {
                return Err(RejectionReason::DistinctSpeechFailed);
            }
        }
        Ok(Self {
            tracks_only: snapshot.tracks_only,
            generation: snapshot.generation.clone(),
            original: original.clone(),
            source: source.clone(),
            episode: episode.into(),
            policy: policy.clone(),
            profiles: snapshot.profiles.clone(),
            solo,
            vectors: SoloVectors::default(),
            query_ranges,
            queries: std::array::from_fn(|_| Vec::new()),
            query_attempts: query_ranges.map(|range| usize::from(range.is_none())),
            failed_channels: query_ranges.map(|range| range.is_none()),
            failed_reference: false,
            finished: false,
        })
    }

    fn check_key(&self, channel: usize) -> String {
        separation::voice_check_key(&self.episode, channel)
    }

    pub(crate) fn interrupt(&self, current: &mut Job) {
        for channel in 0..N {
            if let Some(check) = current
                .extra
                .get_mut("voice_checks")
                .and_then(|v| v.get_mut(self.check_key(channel)))
                && check["id"] == self.episode
                && check["status"] == "checking"
            {
                check["status"] = json!("cancelled");
            }
        }
    }

    fn unchanged(&self, current: &Job, snapshot: &Snapshot) -> bool {
        if !snapshot.enabled
            || snapshot.generation != self.generation
            || snapshot.tracks_only != self.tracks_only
            || snapshot.policy.as_ref() != Some(&self.policy)
            || snapshot.profiles != self.profiles
            || (0..N).any(|channel| {
                current
                    .extra
                    .get("voice_checks")
                    .and_then(|checks| checks.get(self.check_key(channel)))
                    .is_none_or(|check| {
                        check["id"] != self.episode || check["status"] != "checking"
                    })
            })
        {
            return false;
        }
        let source = current
            .extra
            .get("separation_history")
            .and_then(|h| h.get(&self.episode))
            .and_then(|h| serde_json::from_value::<separation::History>(h.clone()).ok())
            .map(|h| *h.original);
        if source.as_ref().is_none_or(|row| {
            separation::source_key(current, row)
                != separation::source_key(&self.original, &self.source)
        }) {
            return false;
        }
        self.references_current(current)
    }

    fn references_current(&self, current: &Job) -> bool {
        let Some(meeting) = meeting(current, self.tracks_only.then_some(&self.source)) else {
            return false;
        };
        self.solo.iter().all(|reference| {
            let Target::Track(track) = &reference.reference.target else { return false; };
            current.document.as_ref().and_then(|d| d.speakers.get(track)) == self.original.document.as_ref().and_then(|d| d.speakers.get(track))
                && assignment(current, track) == assignment(&self.original, track)
                && voice::clips_current(&meeting, &reference.clips)
                && reference.clips.iter().all(|clip| {
                    let old = self.original.document.as_ref().and_then(|d| d.segments.iter().find(|s| s.id == clip.segment_id));
                    let new = current.document.as_ref().and_then(|d| d.segments.iter().find(|s| s.id == clip.segment_id));
                    matches!((old,new),(Some(old),Some(new)) if crate::native::passage_audio_unchanged(current,&self.original,new,old))
                })
        })
    }

    pub(crate) fn step(
        &mut self,
        models: &dyn ApplicationModels,
        root: &Path,
        cancellation: &CancellationToken,
        current: &Job,
        snapshot: &Snapshot,
        audio: &SeparatedAudio<N>,
    ) -> Result<bool, ChildError> {
        if self.finished {
            return Ok(false);
        }
        if cancellation.is_cancelled() {
            return Err(ChildError::Cancelled);
        }
        if !self.unchanged(current, snapshot) {
            self.finished = true;
            return Ok(false);
        }
        self.embed_next(models, root, cancellation, audio)
    }

    fn embed_next(
        &mut self,
        models: &dyn ApplicationModels,
        root: &Path,
        cancellation: &CancellationToken,
        audio: &SeparatedAudio<N>,
    ) -> Result<bool, ChildError> {
        let model = &self.policy.calibration.model;
        if self.vectors.model.as_ref() != Some(model) || self.vectors.generation != self.generation
        {
            self.vectors.model = Some(model.clone());
            self.vectors.generation.clone_from(&self.generation);
            self.vectors.clips.clear();
        }
        while let Some(reference) = self
            .solo
            .iter_mut()
            .find(|r| r.vectors.len() < r.clips.len())
        {
            let clip = &reference.clips[reference.vectors.len()];
            let row = self
                .original
                .document
                .as_ref()
                .and_then(|d| d.segments.iter().find(|s| s.id == clip.segment_id))
                .expect("selected reference");
            let pcm =
                crate::native::passage_recording_path(root, &self.original, row).and_then(|path| {
                    audio::read_pcm16_range(path, clip.start, clip.end)
                        .map_err(std::io::Error::other)
                });
            let Ok(pcm) = pcm else {
                self.failed_reference = true;
                self.finished = true;
                return Ok(true);
            };
            let digest = speakerdesk_core::alignment::pcm_sha256(&pcm);
            let key = (
                clip.segment_id.clone(),
                clip.start.to_bits(),
                clip.end.to_bits(),
            );
            if let Some((prior, vector)) = self.vectors.clips.get(&key)
                && *prior == digest
            {
                reference.vectors.push(vector.clone());
                continue;
            }
            match models.embed_live_voice(&pcm, cancellation) {
                Ok(embedding)
                    if embedding.model == self.policy.calibration.model && embedding.clip.clean =>
                {
                    match voice::normalized(&embedding.clip.vector, embedding.model.dimension) {
                        Ok(vector) => {
                            self.vectors.clips.insert(key, (digest, vector.clone()));
                            reference.vectors.push(vector);
                        }
                        Err(_) => self.failed_reference = true,
                    }
                }
                Err(
                    error @ (ChildError::ProcessLost { .. }
                    | ChildError::Timeout
                    | ChildError::Cancelled),
                ) => return Err(error),
                _ => self.failed_reference = true,
            }
            if self.failed_reference {
                self.finished = true;
            }
            return Ok(true);
        }
        if let Some(channel) = (0..N).find(|channel| self.query_attempts[*channel] == 0) {
            let (start, end) = self.query_ranges[channel].expect("selected speech query");
            self.query_attempts[channel] += 1;
            let Some(pcm) = audio
                .channels
                .get(channel)
                .and_then(|pcm| pcm.get(start..end))
            else {
                self.failed_channels[channel] = true;
                return Ok(true);
            };
            let pcm = voice::separation::query_pcm(pcm)
                .map_err(|e| ChildError::failed(e.to_string(), false))?;
            match models.embed_live_voice(&pcm, cancellation) {
                Ok(embedding)
                    if embedding.model == self.policy.calibration.model && embedding.clip.clean =>
                {
                    match voice::normalized(&embedding.clip.vector, embedding.model.dimension) {
                        Ok(vector) => self.queries[channel].push(vector),
                        Err(_) => self.failed_channels[channel] = true,
                    }
                }
                Err(
                    error @ (ChildError::ProcessLost { .. }
                    | ChildError::Timeout
                    | ChildError::Cancelled),
                ) => return Err(error),
                _ => self.failed_channels[channel] = true,
            }
            return Ok(true);
        }
        self.finished = true;
        Ok(false)
    }

    /// Called in the separation publication transaction after the accepted group
    /// exists. It never creates a People record or changes any voice profile.
    pub(crate) fn apply(&self, current: &mut Job, snapshot: &Snapshot) -> bool {
        let fresh = self.finished && !self.failed_reference && self.unchanged(current, snapshot);
        let result = if fresh {
            self.propose(snapshot)
        } else {
            std::array::from_fn(|_| None)
        };
        let mut changed = false;
        for (channel, matched) in result.iter().enumerate() {
            let assigned = matched
                .as_ref()
                .is_some_and(|matched| self.assign(current, snapshot, channel, matched));
            let status = if !fresh {
                "cancelled"
            } else if assigned {
                "matched"
            } else if matched.is_some() {
                "cancelled"
            } else {
                "unknown"
            };
            if let Some(check) = current
                .extra
                .get_mut("voice_checks")
                .and_then(|v| v.get_mut(self.check_key(channel)))
                && check["id"] == self.episode
                && check["status"] == "checking"
            {
                check["status"] = json!(status);
            }
            changed |= assigned;
        }
        changed
    }

    fn propose(&self, snapshot: &Snapshot) -> [Option<Match>; N] {
        let mut references: Vec<_> = self
            .solo
            .iter()
            .filter_map(|solo| {
                let mut reference = solo.reference.clone();
                reference.centroid =
                    voice::separation::centroid(&self.policy.calibration.model, &solo.vectors)
                        .ok()?;
                Some(reference)
            })
            .collect();
        if !self.tracks_only {
            references.extend(
                self.profiles
                    .iter()
                    .filter(|p| snapshot.people.get(&p.person_id).is_ok())
                    .map(|profile| Reference {
                        target: Target::Person {
                            person_id: profile.person_id.clone(),
                            profile_version: profile.version.clone(),
                        },
                        person_id: Some(profile.person_id.clone()),
                        centroid: profile.centroid.clone(),
                    }),
            );
        }
        let channels = std::array::from_fn(|channel| {
            if self.failed_channels[channel] {
                Vec::new()
            } else {
                self.queries[channel].clone()
            }
        });
        let matches = voice::separation::propose(
            &self.policy,
            &self.policy.separator_model,
            &self.policy.calibration.model,
            &channels,
            &references,
        )
        .unwrap_or_else(|_| std::array::from_fn(|_| None));
        if self.tracks_only && matches.iter().any(Option::is_none) {
            std::array::from_fn(|_| None)
        } else {
            matches
        }
    }

    fn assign(
        &self,
        current: &mut Job,
        snapshot: &Snapshot,
        channel: usize,
        matched: &Match,
    ) -> bool {
        let (track, name, person) = match &matched.target {
            Target::Track(track) => {
                let Some(name) = current
                    .document
                    .as_ref()
                    .and_then(|d| d.speakers.get(track))
                    .cloned()
                else {
                    return false;
                };
                (track.clone(), name, None)
            }
            Target::Person { person_id, .. } => {
                let Ok(person) = snapshot.people.get(person_id) else {
                    return false;
                };
                let tracks: Vec<_> = current
                    .document
                    .iter()
                    .flat_map(|d| d.speakers.keys())
                    .filter(|track| {
                        assignment(current, track)
                            .is_some_and(|a| a["person_id"].as_str() == Some(person_id))
                    })
                    .collect();
                if let [track] = tracks.as_slice() {
                    let name = current
                        .document
                        .as_ref()
                        .expect("assigned document")
                        .speakers[*track]
                        .clone();
                    ((*track).clone(), name, None)
                } else {
                    (
                        self.check_key(channel),
                        person.name.clone(),
                        Some(person.id.clone()),
                    )
                }
            }
        };
        if person.is_some() && assignment(current, &track).is_some() {
            return false;
        }
        let Some(row) = current.document.as_mut().and_then(|d| {
            d.segments.iter_mut().find(|row| {
                row.separation
                    .as_ref()
                    .is_some_and(|v| v.episode_id == self.episode && v.channel == channel as u8)
            })
        }) else {
            return false;
        };
        if row.speaker != "unassigned"
            || row
                .protected_fields
                .as_ref()
                .is_some_and(|fields| !fields.is_empty())
        {
            return false;
        }
        let accepted = current
            .extra
            .get("separation_history")
            .and_then(|h| h.get(&self.episode))
            .and_then(|h| serde_json::from_value::<separation::History>(h.clone()).ok());
        if accepted.as_ref().is_none_or(|h| {
            h.accepted
                .get(channel)
                .map(speakerdesk_core::live::segment_version)
                != Some(speakerdesk_core::live::segment_version(row))
        }) {
            return false;
        }
        row.speaker = track.clone();
        row.rest.insert("separation_identity".into(), json!({"source":"automatic_voice","score":matched.score,
            "margin":matched.margin,"dataset_id":self.policy.calibration.dataset_id,"model":self.policy.calibration.model}));
        current
            .document
            .as_mut()
            .expect("accepted document")
            .speakers
            .entry(track.clone())
            .or_insert(name.clone());
        if let Some(person_id) = person {
            current
                .extra
                .entry("speaker_assignments")
                .or_insert_with(|| json!({}))[&track] = json!({
                "person_id":person_id,"meeting_id":current.id,"track_id":track,"name":name,
                "source":"automatic_voice","confirmed":false,"evidence":{"separation_episode":self.episode,
                    "score":matched.score,"margin":matched.margin,"dataset_id":self.policy.calibration.dataset_id}
            });
        }
        // Restore compares against the machine-authored accepted version. Names
        // inferred here are not user corrections and must not prevent restoration.
        if let Some(row) = current
            .document
            .as_ref()
            .and_then(|d| {
                d.segments
                    .iter()
                    .find(|r| r.id == format!("{}-{channel}", self.episode))
            })
            .cloned()
        {
            current
                .extra
                .get_mut("separation_history")
                .expect("accepted history")[&self.episode]["accepted"][channel] =
                serde_json::to_value(row).expect("accepted row");
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routes::AppState;
    use speakerdesk_core::store::JobStore;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const EPISODE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    struct Model {
        qualified: bool,
        tracks_only: bool,
        response: Option<separation::SeparatedVoices>,
        calls: AtomicUsize,
    }
    impl ApplicationModels for Model {
        fn infer(
            &self,
            _: &Job,
            _: &CancellationToken,
        ) -> Result<speakerdesk_core::document::Document, String> {
            unreachable!()
        }
        fn separation_available(&self) -> bool {
            self.response.is_some()
        }
        fn separate_passage_with_evidence(
            &self,
            _: &[f32],
            _: &str,
            _: &CancellationToken,
        ) -> Result<separation::SeparatedVoices, String> {
            self.response
                .clone()
                .ok_or_else(|| "unavailable".to_string())
        }
        fn separated_voice_policy(&self, separator: &str) -> Option<Policy> {
            (self.qualified && !self.tracks_only).then(|| Policy {
                separator_model: separator.into(),
                ..policy()
            })
        }
        fn automatic_track_policy(&self) -> Option<Policy> {
            self.qualified.then(policy)
        }
        fn embed_voice(
            &self,
            pcm: &[f32],
            _: &CancellationToken,
        ) -> Result<speakerdesk_core::ipc::VoiceEmbedding, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let average = pcm.iter().sum::<f32>() / pcm.len() as f32;
            Ok(speakerdesk_core::ipc::VoiceEmbedding {
                model: policy().calibration.model,
                clip: voice::ClipEmbedding {
                    clean: true,
                    vector: if average < 0.2 {
                        vec![1., 0., 0.]
                    } else {
                        vec![0., 1., 0.]
                    },
                },
            })
        }
    }
    fn policy() -> Policy {
        Policy {
            separator_model: separation::MODEL.into(),
            calibration: voice::Calibration::new(
                voice::VoiceModel::new("test-model", "r1", "a".repeat(64), 3, 16000).unwrap(),
                "synthetic-separation-test",
                0.9,
                0.1,
                12,
                12,
                0.,
                0.,
                2,
            )
            .unwrap(),
        }
    }
    fn fixture() -> (
        tempfile::TempDir,
        AppState,
        Job,
        Segment,
        SeparatedAudio,
        Model,
    ) {
        let root = tempfile::tempdir().unwrap();
        let app = AppState::open(root.path()).unwrap();
        let job: Job = serde_json::from_value(json!({
            "id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","name":"sample","status":"ready","language":"en",
            "duration":12.,"created":0.,"updated":0.,"document":{"provenance":{"kind":"local_inference"},
                "speakers":{"speaker_0":"Ada","speaker_1":"Speaker 2"},"segments":[
                    {"id":"a1","speaker":"speaker_0","start":0.,"end":2.,"text":"first","review":false},
                    {"id":"a2","speaker":"speaker_0","start":2.,"end":4.,"text":"second","review":false},
                    {"id":"b1","speaker":"speaker_1","start":4.,"end":6.,"text":"third","review":false},
                    {"id":"b2","speaker":"speaker_1","start":6.,"end":8.,"text":"fourth","review":false},
                    {"id":"mix","speaker":"multiple_speakers","start":8.,"end":12.,"text":"mixed originals","audio_revision":0,
                        "speaker_activity":{"audio_revision":0,"observed_end_sample":192000,"regions":[{"start_sample":128000,"end_sample":192000,"speakers":["speaker_0","speaker_1"]}]}}
                ]},"speaker_assignments":{"speaker_0":{"person_id":"ada","name":"Ada","source":"manual","confirmed":true}}
        })).unwrap();
        let folder = root.path().join(job.id.as_str());
        std::fs::create_dir_all(&folder).unwrap();
        let mut writer = audio::RecordingWriter::create(folder.join("audio.wav")).unwrap();
        writer.write_samples(&vec![0.1; 64000]).unwrap();
        writer.write_samples(&vec![0.25; 64000]).unwrap();
        writer.write_samples(&vec![0.3; 64000]).unwrap();
        drop(writer);
        let source = job
            .document
            .as_ref()
            .unwrap()
            .segments
            .last()
            .unwrap()
            .clone();
        let audio = SeparatedAudio {
            model: separation::MODEL.into(),
            channels: [vec![0.25; 64000], vec![0.1; 64000]],
        };
        app.insert_job(job.clone());
        (
            root,
            app,
            job,
            source,
            audio,
            Model {
                qualified: true,
                tracks_only: false,
                response: None,
                calls: AtomicUsize::new(0),
            },
        )
    }
    fn complete<const N: usize>(
        app: &AppState,
        model: &Model,
        state: &mut Identity<N>,
        audio: &SeparatedAudio<N>,
    ) {
        loop {
            let (job, snapshot) = {
                let store = app.store();
                (
                    store.get(&state.original.id, false).unwrap().unwrap(),
                    Snapshot::load(&store, model, &audio.model).unwrap(),
                )
            };
            let before = model.calls.load(Ordering::SeqCst);
            if !state
                .step(
                    model,
                    app.data_dir(),
                    &CancellationToken::new(),
                    &job,
                    &snapshot,
                    audio,
                )
                .unwrap()
            {
                break;
            }
            assert_eq!(
                model.calls.load(Ordering::SeqCst),
                before + 1,
                "one embedding per scheduling step"
            );
        }
    }
    fn accepted(job: &mut Job, source: &Segment) {
        accept_group(job, source, 2)
    }
    fn accept_group(job: &mut Job, source: &Segment, count: usize) {
        let source_key = separation::source_key(job, source);
        let voices = (0..count)
            .map(|channel| separation::CandidateVoice {
                text: format!("voice {channel}"),
                language: "en".into(),
                review: false,
                transcription_review: None,
            })
            .collect();
        job.document
            .as_mut()
            .unwrap()
            .segments
            .iter_mut()
            .find(|row| row.id == source.id)
            .unwrap()
            .separation_candidate = Some(Box::new(separation::Candidate {
            id: EPISODE.into(),
            source_key,
            original: Box::new(source.clone()),
            voices,
            model: separation::model_for(count).unwrap().into(),
            speech_ranges: Default::default(),
        }));
        separation::accept(job, &source.id, EPISODE).unwrap();
    }
    fn rows(job: &Job) -> Vec<&Segment> {
        job.document
            .as_ref()
            .unwrap()
            .segments
            .iter()
            .filter(|r| r.separation.is_some())
            .collect()
    }

    #[test]
    fn third_voice_can_match_without_guessing_a_missing_or_duplicate_voice() {
        for duplicate in [false, true] {
            let (_root, app, mut job, source, _, model) = fixture();
            accept_group(&mut job, &source, 3);
            app.insert_job(job.clone());
            let audio = SeparatedAudio {
                model: separation::THREE_MODEL.into(),
                channels: [vec![0.25; 64000], vec![0.1; 64000], vec![0.1; 64000]],
            };
            let ranges = [
                vec![(0, 64000)],
                vec![(0, if duplicate { 64000 } else { 16000 })],
                vec![(0, 64000)],
            ];
            let mut state = Identity::begin(
                &model,
                &mut app.store(),
                &job,
                &source,
                EPISODE,
                &audio,
                &ranges,
            )
            .unwrap()
            .unwrap();
            complete(&app, &model, &mut state, &audio);
            let mut current = app.store().get(&job.id, false).unwrap().unwrap();
            let snapshot = Snapshot::load(&app.store(), &model, &audio.model).unwrap();
            state.apply(&mut current, &snapshot);
            let assigned: Vec<_> = rows(&current)
                .iter()
                .map(|row| row.speaker.as_str())
                .collect();
            assert_eq!(
                assigned,
                if duplicate {
                    ["unassigned", "unassigned", "unassigned"]
                } else {
                    ["speaker_1", "unassigned", "speaker_0"]
                }
            );
            assert!(app.store().voice_profiles().unwrap().is_empty());
            separation::restore(&mut current, EPISODE).unwrap();
            assert!(rows(&current).is_empty());
        }
    }

    #[test]
    fn each_split_checks_new_channels_but_identical_solo_clips_only_run_once_per_batch() {
        let (root, app, mut job, source, audio, model) = fixture();
        accepted(&mut job, &source);
        // The two reference windows for speaker 0 come from the same long row.
        job.duration = Some(24.);
        let rows = &mut job.document.as_mut().unwrap().segments;
        let mut long = rows.remove(0);
        rows.remove(0);
        long.start = 12.;
        long.end = 24.;
        rows.push(long);
        let mut batch = SoloVectors::default();
        for expected in [6, 8, 11] {
            // Change one window without changing its path, id or sample range.
            let mut writer =
                audio::RecordingWriter::create(root.path().join(job.id.as_str()).join("audio.wav"))
                    .unwrap();
            for level in [0.1, 0.25, 0.3] {
                writer.write_samples(&vec![level; 64000]).unwrap();
            }
            let first = if expected == 11 { 0.12 } else { 0.1 };
            writer.write_samples(&vec![first; 96000]).unwrap();
            writer.write_samples(&vec![0.11; 96000]).unwrap();
            drop(writer);
            app.insert_job(job.clone());
            let mut state = Identity::begin(
                &model,
                &mut app.store(),
                &job,
                &source,
                EPISODE,
                &audio,
                &[vec![(0, 64000)], vec![(0, 64000)]],
            )
            .unwrap()
            .unwrap();
            state.vectors = batch;
            complete(&app, &model, &mut state, &audio);
            batch = state.vectors;
            assert_eq!(model.calls.load(Ordering::SeqCst), expected);
        }
    }

    #[test]
    fn association_is_acoustic_and_keeps_existing_manual_people_and_restore() {
        let (_root, app, job, source, audio, model) = fixture();
        let profiles_before = app.store().voice_profiles().unwrap();
        let mut accepted_job = job.clone();
        accepted(&mut accepted_job, &source);
        app.insert_job(accepted_job.clone());
        let mut state = Identity::begin(
            &model,
            &mut app.store(),
            &accepted_job,
            &source,
            EPISODE,
            &audio,
            &[vec![(0, 64000)], vec![(0, 64000)]],
        )
        .unwrap()
        .unwrap();
        complete(&app, &model, &mut state, &audio);
        assert_eq!(model.calls.load(Ordering::SeqCst), 6);
        let snapshot = Snapshot::load(&app.store(), &model, separation::MODEL).unwrap();
        let mut current = app.store().get(&job.id, false).unwrap().unwrap();
        current.name = "unrelated renamed meeting".into();
        current.revision += 7;
        current.document.as_mut().unwrap().segments[0].text = "retained human words".into();
        let manual = current.extra["speaker_assignments"]["speaker_0"].clone();
        assert!(state.apply(&mut current, &snapshot));
        assert_eq!(
            rows(&current)
                .iter()
                .map(|r| r.speaker.as_str())
                .collect::<Vec<_>>(),
            vec!["speaker_1", "speaker_0"]
        );
        assert_eq!(current.extra["speaker_assignments"]["speaker_0"], manual);
        assert_eq!(current.name, "unrelated renamed meeting");
        assert_eq!(
            current.document.as_ref().unwrap().segments[0].text,
            "retained human words"
        );
        assert_eq!(app.store().voice_profiles().unwrap(), profiles_before);
        separation::restore(&mut current, EPISODE).unwrap();
        assert_eq!(
            current
                .document
                .as_ref()
                .unwrap()
                .segments
                .last()
                .unwrap()
                .text,
            "mixed originals"
        );
    }

    #[test]
    fn pending_identity_cannot_override_source_edits_preference_reset_or_accepted_corrections() {
        for mode in ["speaker", "bounds", "source", "off_on", "row_edit"] {
            let (_root, app, job, source, audio, model) = fixture();
            let mut accepted_job = job.clone();
            accepted(&mut accepted_job, &source);
            app.insert_job(accepted_job.clone());
            let mut state = Identity::begin(
                &model,
                &mut app.store(),
                &accepted_job,
                &source,
                EPISODE,
                &audio,
                &[vec![(0, 64000)], vec![(0, 64000)]],
            )
            .unwrap()
            .unwrap();
            complete(&app, &model, &mut state, &audio);
            if mode == "off_on" {
                app.store().set_recognition(false).unwrap();
                app.store().set_recognition(true).unwrap();
            }
            let snapshot = Snapshot::load(&app.store(), &model, separation::MODEL).unwrap();
            let mut current = app.store().get(&job.id, false).unwrap().unwrap();
            match mode {
                "speaker" => {
                    current
                        .document
                        .as_mut()
                        .unwrap()
                        .speakers
                        .insert("speaker_0".into(), "Manual change".into());
                }
                "bounds" => {
                    current.document.as_mut().unwrap().segments[0].start = 0.5;
                }
                "source" => {
                    current.source_file = Some("changed.wav".into());
                }
                _ => {}
            }
            if mode == "row_edit" {
                let row = current
                    .document
                    .as_mut()
                    .unwrap()
                    .segments
                    .iter_mut()
                    .find(|r| r.separation.as_ref().is_some_and(|v| v.channel == 0))
                    .unwrap();
                row.speaker = "speaker_0".into();
                row.text = "human words".into();
                row.protected_fields = Some(vec!["speaker".into(), "text".into()]);
            }
            state.apply(&mut current, &snapshot);
            if mode == "row_edit" {
                assert_eq!(rows(&current)[0].text, "human words");
                assert_eq!(rows(&current)[0].speaker, "speaker_0");
                assert_eq!(
                    current.extra["voice_checks"][state.check_key(0)]["status"],
                    "cancelled"
                );
            } else {
                assert!(
                    rows(&current).iter().all(|row| row.speaker == "unassigned"),
                    "{mode}"
                );
            }
        }
    }

    #[test]
    fn absent_separated_calibration_consumes_no_model_work_or_identity_check() {
        let (_root, app, job, source, audio, mut model) = fixture();
        let mut job = job;
        accepted(&mut job, &source);
        app.insert_job(job.clone());
        model.qualified = false;
        assert!(
            Identity::begin(
                &model,
                &mut app.store(),
                &job,
                &source,
                EPISODE,
                &audio,
                &[vec![(0, 64000)], vec![(0, 64000)]]
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(model.calls.load(Ordering::SeqCst), 0);
        assert!(
            !app.store()
                .get(&job.id, false)
                .unwrap()
                .unwrap()
                .extra
                .contains_key("voice_checks")
        );
    }

    fn remember_lin(app: &AppState, job: &Job) -> VoiceProfile {
        let person = app
            .store()
            .edit_person(|people| {
                let person = people.create_with_id("Lin", 0., "lin").unwrap();
                Ok::<_, StoreError>((person.clone(), person))
            })
            .unwrap();
        let profile = VoiceProfile {
            person_id: person.id.clone(),
            version: "v1".into(),
            enrolled_at: 0.,
            model: policy().calibration.model,
            centroid: vec![1., 0., 0.],
            clips: Vec::new(),
            consent: EXPLICIT_REMEMBER_VOICE.into(),
        };
        let generation = app.store().voice_generation(&person.id).unwrap().unwrap();
        assert!(
            app.store()
                .publish_voice(&job.id, generation, &profile, |_| Ok::<_, StoreError>(true))
                .unwrap()
        );
        profile
    }

    #[test]
    fn undo_removes_only_unused_automatic_tracks_and_keeps_the_saved_voice() {
        let (root, app, mut job, source, _, model) = fixture();
        job.document
            .as_mut()
            .unwrap()
            .segments
            .retain(|s| s.id == source.id);
        remember_lin(&app, &job);
        let profiles = app.store().voice_profiles().unwrap();
        accept_group(&mut job, &source, 3);
        app.insert_job(job.clone());
        let audio = SeparatedAudio {
            model: separation::THREE_MODEL.into(),
            channels: [vec![0.25; 64000], vec![0.25; 64000], vec![0.1; 64000]],
        };
        let mut state = Identity::begin(
            &model,
            &mut app.store(),
            &job,
            &source,
            EPISODE,
            &audio,
            &std::array::from_fn(|_| vec![(0, 64000)]),
        )
        .unwrap()
        .unwrap();
        complete(&app, &model, &mut state, &audio);
        let snapshot = Snapshot::load(&app.store(), &model, &audio.model).unwrap();
        let mut matched = app.store().get(&job.id, false).unwrap().unwrap();
        assert!(state.apply(&mut matched, &snapshot));
        let key = state.check_key(2);
        assert_eq!(rows(&matched)[2].speaker, key);
        assert_eq!(matched.document.as_ref().unwrap().speakers[&key], "Lin");
        for mode in ["reused", "confirmed", "renamed", "manual"] {
            let mut current = matched.clone();
            let doc = current.document.as_mut().unwrap();
            let assignment = &mut current.extra.get_mut("speaker_assignments").unwrap()[&key];
            match mode {
                "reused" => {
                    let mut other = source.clone();
                    other.id = "another".into();
                    other.speaker = key.clone();
                    doc.segments.push(other);
                }
                "confirmed" => assignment["confirmed"] = json!(true),
                "renamed" => *doc.speakers.get_mut(&key).unwrap() = "Local name".into(),
                "manual" => assignment["source"] = json!("manual"),
                _ => unreachable!(),
            }
            let expected = doc.speakers.clone();
            let assignments = current.extra["speaker_assignments"].clone();
            separation::restore(&mut current, EPISODE).unwrap();
            assert_eq!(current.document.unwrap().speakers, expected, "{mode}");
            assert_eq!(current.extra["speaker_assignments"], assignments, "{mode}");
        }
        app.insert_job(matched);
        app.store()
            .update_job(&job.id, |current| separation::restore(current, EPISODE))
            .unwrap()
            .unwrap();
        drop(app);
        let reopened = AppState::open(root.path()).unwrap();
        let saved = reopened.store().get(&job.id, false).unwrap().unwrap();
        let document = saved.document.unwrap();
        assert_eq!(document.segments, [source]);
        assert!(!document.speakers.contains_key(&key));
        assert_eq!(
            saved.extra["speaker_assignments"],
            job.extra["speaker_assignments"]
        );
        assert!(saved.extra["voice_checks"].as_object().unwrap().is_empty());
        assert_eq!(reopened.store().voice_profiles().unwrap(), profiles);
    }

    #[test]
    fn one_consented_profile_can_match_but_forget_replace_and_interrupt_win() {
        for mode in ["match", "forget", "replace", "interrupt"] {
            let (_root, app, mut job, source, mut audio, model) = fixture();
            job.document
                .as_mut()
                .unwrap()
                .segments
                .retain(|row| row.id == source.id);
            app.insert_job(job.clone());
            let profile = remember_lin(&app, &job);
            // Channel B has no compatible known voice; A must still be useful.
            audio.channels.swap(0, 1);
            let mut accepted_job = job.clone();
            accepted(&mut accepted_job, &source);
            app.insert_job(accepted_job.clone());
            let mut state = Identity::begin(
                &model,
                &mut app.store(),
                &accepted_job,
                &source,
                EPISODE,
                &audio,
                &[vec![(0, 64000)], vec![(0, 64000)]],
            )
            .unwrap()
            .unwrap();
            complete(&app, &model, &mut state, &audio);
            match mode {
                "forget" => app.store().forget_voice(&profile.person_id).unwrap(),
                "replace" => {
                    let mut replacement = profile.clone();
                    replacement.version = "v2".into();
                    let generation = app
                        .store()
                        .voice_generation(&profile.person_id)
                        .unwrap()
                        .unwrap();
                    assert!(
                        app.store()
                            .publish_voice(
                                &job.id,
                                generation,
                                &replacement,
                                |_| Ok::<_, StoreError>(true)
                            )
                            .unwrap()
                    );
                }
                _ => {}
            }
            let profiles_before = app.store().voice_profiles().unwrap();
            let snapshot = Snapshot::load(&app.store(), &model, separation::MODEL).unwrap();
            let mut current = app.store().get(&job.id, false).unwrap().unwrap();
            if mode == "interrupt" {
                state.interrupt(&mut current);
                current.extra["voice_checks"][state.check_key(1)] =
                    json!({"id":"newer-check","status":"checking"});
                state.interrupt(&mut current);
            }
            state.apply(&mut current, &snapshot);
            if mode == "match" {
                assert_eq!(rows(&current)[0].speaker, state.check_key(0));
                assert_eq!(rows(&current)[1].speaker, "unassigned");
                assert_eq!(
                    current.document.as_ref().unwrap().speakers[&state.check_key(0)],
                    "Lin"
                );
                assert_eq!(
                    current.extra["speaker_assignments"][state.check_key(0)]["confirmed"],
                    false
                );
            } else {
                assert!(
                    rows(&current).iter().all(|row| row.speaker == "unassigned"),
                    "{mode}"
                );
                if mode == "interrupt" {
                    assert_eq!(
                        current.extra["voice_checks"][state.check_key(1)]["id"],
                        "newer-check"
                    );
                }
            }
            assert_eq!(app.store().voice_profiles().unwrap(), profiles_before);
            assert_eq!(
                app.store().people().unwrap().get("lin").unwrap().name,
                "Lin"
            );
        }
    }

    fn automatic_fixture() -> (
        tempfile::TempDir,
        AppState,
        super::super::OperationGuard,
        Job,
        separation::Candidate,
        SeparatedAudio,
        Vec<f32>,
        Model,
    ) {
        let (root, app, mut job, _, mut audio, model) = fixture();
        job.kind = speakerdesk_core::document::JobKind::Meeting;
        // Both second-speaker references occur *after* the overlap.
        let segments = &mut job.document.as_mut().unwrap().segments;
        segments[2..].rotate_right(1);
        for row in &mut segments[3..] {
            row.start += 4.;
            row.end += 4.;
        }
        let source = &mut segments[2];
        source.start = 4.;
        source.end = 8.;
        source.speaker_activity = Some(json!({"audio_revision":0,"observed_end_sample":128000,
            "regions":[{"start_sample":64000,"end_sample":128000,"speakers":["speaker_0","speaker_1"]}]}));
        let source = source.clone();
        job.extra.insert(
            "passage_separation".into(),
            json!({"id":EPISODE,"segment_id":"mix"}),
        );
        let operation = app
            .begin_refinement_operation(&mut app.store(), &mut job)
            .unwrap();
        let candidate = separation::Candidate {
            id: EPISODE.into(),
            source_key: separation::source_key(&job, &source),
            original: Box::new(source),
            voices: ["Mixed now", "originals tomorrow"]
                .into_iter()
                .map(|text| separation::CandidateVoice {
                    text: text.into(),
                    language: "en".into(),
                    review: false,
                    transcription_review: None,
                })
                .collect(),
            model: audio.model.clone(),
            speech_ranges: vec![vec![(0, 64000)], vec![(0, 64000)]],
        };
        for (i, channel) in audio.channels.iter_mut().enumerate() {
            for (j, sample) in channel.iter_mut().enumerate() {
                *sample += 0.08 * ((j as f32) * [0.1, 0.31][i]).sin();
            }
        }
        let path = root.path().join(job.id.as_str()).join("audio.wav");
        let mut writer = audio::RecordingWriter::create(path).unwrap();
        writer.write_samples(&audio.channels[1]).unwrap();
        let mix: Vec<_> = audio.channels[0]
            .iter()
            .zip(&audio.channels[1])
            .map(|(a, b)| a + b)
            .collect();
        writer.write_samples(&mix).unwrap();
        writer.write_samples(&audio.channels[0]).unwrap();
        drop(writer);
        (root, app, operation, job, candidate, audio, mix, model)
    }

    #[test]
    fn finished_meeting_publishes_verified_tracks_or_keeps_original_without_any_decision() {
        for distinct in [true, false] {
            let (root, app, operation, mut job, mut candidate, audio, _, mut model) =
                automatic_fixture();
            job.extra.remove("passage_separation");
            app.insert_job(job.clone());
            if !distinct {
                candidate.voices[0].text = candidate.voices[1].text.clone();
            }
            model.tracks_only = true;
            model.response = Some((
                audio,
                candidate.voices.try_into().unwrap(),
                candidate.speech_ranges.try_into().unwrap(),
            ));
            crate::routes::separation::finish_meeting(&operation, &model);
            drop(operation);
            drop(app);
            let reopened = AppState::open(root.path()).unwrap();
            let mut saved = reopened.store().get(&job.id, false).unwrap().unwrap();
            assert!(!saved.extra.contains_key("passage_separation"));
            if distinct {
                let pair = rows(&saved);
                assert_eq!(
                    pair.iter()
                        .map(|row| row.speaker.as_str())
                        .collect::<Vec<_>>(),
                    ["speaker_1", "speaker_0"]
                );
                let episode = pair[0].separation.as_ref().unwrap().episode_id.clone();
                separation::restore(&mut saved, &episode).unwrap();
                assert_eq!(saved.document.unwrap().segments[2], *candidate.original);
            } else {
                assert!(rows(&saved).is_empty());
                let row = &saved.document.unwrap().segments[2];
                assert_eq!(row.text, candidate.original.text);
                assert!(row.separation_candidate.is_none());
                assert!(!saved.extra.contains_key("separation_error"));
            }
        }
    }

    #[test]
    fn automatic_pair_matches_later_and_earlier_solo_audio_and_restores_exact_original() {
        let (_root, app, operation, mut current, candidate, audio, pcm, model) =
            automatic_fixture();
        let pair =
            VerifiedPair::prepare(&operation, &model, &current, &candidate, &audio, &pcm).unwrap();
        assert_eq!(model.calls.load(Ordering::SeqCst), 6);
        assert_eq!(
            app.store()
                .get(&current.id, false)
                .unwrap()
                .unwrap()
                .document,
            current.document
        );
        let snapshot = Snapshot::automatic(&app.store(), &model).unwrap();
        current.document.as_mut().unwrap().segments[2].separation_candidate =
            Some(Box::new(candidate.clone()));
        current.document.as_mut().unwrap().segments[0].text = "kept edit".into();
        let manual = current.extra["speaker_assignments"].clone();
        assert!(pair.try_accept(&mut current, &snapshot));
        let assigned = rows(&current);
        assert_eq!(assigned.len(), 2);
        assert_eq!(assigned[0].speaker, "speaker_1");
        assert_eq!(assigned[1].speaker, "speaker_0");
        assert!(assigned.iter().all(|r| r.rest["voice_eligible"] == false));
        assert_eq!(manual, current.extra["speaker_assignments"]);
        assert!(app.store().voice_profiles().unwrap().is_empty());
        separation::restore(&mut current, EPISODE).unwrap();
        assert_eq!(
            current.document.as_ref().unwrap().segments[2],
            *candidate.original
        );
        assert_eq!(
            current.document.as_ref().unwrap().segments[0].text,
            "kept edit"
        );
    }

    #[test]
    fn automatic_pair_rejects_unsafe_audio_transcripts_and_identity_evidence() {
        for mode in [
            "silent",
            "constant",
            "near_copy",
            "leaked",
            "copy_of_mix",
            "same_voice",
            "missing_speech",
            "duplicate",
            "subset",
            "lost_words",
            "partial",
            "review",
            "unreadable",
            "other_input",
            "no_reference",
            "deleted",
            "protected",
            "same_person",
            "disabled",
            "unqualified",
            "cancelled",
        ] {
            let (_root, app, operation, mut job, mut candidate, mut audio, pcm, mut model) =
                automatic_fixture();
            let rows = &mut job.document.as_mut().unwrap().segments;
            match mode {
                "silent" => audio.channels[1].fill(0.),
                "constant" => audio.channels[1].fill(0.1),
                "near_copy" => {
                    audio.channels[1] = audio.channels[0].iter().map(|v| -0.5 * v + 0.22).collect()
                }
                "leaked" => {
                    audio.channels[1] = audio.channels[1]
                        .iter()
                        .zip(&audio.channels[0])
                        .map(|(a, b)| a + 0.8 * (b - 0.25))
                        .collect()
                }
                "copy_of_mix" => {
                    audio.channels[0] = pcm.clone();
                    audio.channels[1] = pcm
                        .iter()
                        .enumerate()
                        .map(|(i, _)| 0.1 + 0.08 * ((i as f32) * 0.43).sin())
                        .collect();
                }
                "same_voice" => audio.channels[1].iter_mut().for_each(|v| *v += 0.2),
                "missing_speech" => candidate.speech_ranges[1].clear(),
                "duplicate" => {
                    candidate.voices[0].text = "mixed originals".into();
                    candidate.voices[1].text = "MIXED, ORIGINALS!".into();
                }
                "subset" => candidate.voices[1].text = "Mixed now originals".into(),
                "lost_words" => candidate.voices[1].text = "another sentence".into(),
                "partial" => {
                    candidate.voices[1].transcription_review = Some(json!({"partial_text":true}))
                }
                "review" => candidate.voices[0].review = true,
                "unreadable" => candidate.voices[0].text = "Mixed �".into(),
                "other_input" => rows[0].capture_source = Some(json!({"source_id":"system"})),
                "no_reference" => rows.truncate(3),
                "deleted" => {
                    rows[0].rest.insert("deleted".into(), json!(true));
                }
                "protected" => rows[0].protected_fields = Some(vec!["speaker".into()]),
                "same_person" => {
                    job.extra.get_mut("speaker_assignments").unwrap()["speaker_1"] =
                        json!({"person_id":"ada"})
                }
                "disabled" => app.store().set_recognition(false).unwrap(),
                "unqualified" => model.qualified = false,
                "cancelled" => operation.cancellation.cancel(),
                _ => unreachable!(),
            }
            assert!(
                VerifiedPair::prepare(&operation, &model, &job, &candidate, &audio, &pcm).is_none(),
                "{mode}"
            );
            assert!(!job.extra.contains_key("separation_history"));
        }
    }

    #[test]
    fn stale_pair_publication_leaves_comparison_and_user_changes_intact() {
        for mode in [
            "changed_text",
            "changed_candidate",
            "deleted_reference",
            "new_assignment",
            "source",
            "off_on",
            "protected",
            "new_generation",
            "cancelled",
        ] {
            let (_root, app, operation, mut current, candidate, audio, pcm, model) =
                automatic_fixture();
            let pair =
                VerifiedPair::prepare(&operation, &model, &current, &candidate, &audio, &pcm)
                    .unwrap();
            let rows = &mut current.document.as_mut().unwrap().segments;
            rows[2].separation_candidate = Some(Box::new(candidate.clone()));
            match mode {
                "changed_text" => rows[2].text = "human correction".into(),
                "changed_candidate" => {
                    rows[2].separation_candidate.as_mut().unwrap().voices[1].text =
                        "wrong result".into()
                }
                "deleted_reference" => {
                    rows[0].rest.insert("deleted".into(), json!(true));
                }
                "new_assignment" => {
                    current.extra.get_mut("speaker_assignments").unwrap()["speaker_0"] =
                        json!({"person_id":"new"})
                }
                "source" => current.source_file = Some("different.wav".into()),
                "off_on" => {
                    app.store().set_recognition(false).unwrap();
                    app.store().set_recognition(true).unwrap();
                }
                "protected" => rows[2].protected_fields = Some(vec!["text".into()]),
                "new_generation" => {
                    current
                        .extra
                        .insert("operation_generation".into(), json!(99));
                }
                "cancelled" => operation.cancellation.cancel(),
                _ => unreachable!(),
            }
            let snapshot = Snapshot::automatic(&app.store(), &model).unwrap();
            let before = current.clone();
            assert!(!pair.try_accept(&mut current, &snapshot), "{mode}");
            assert_eq!(current, before, "{mode}");
        }
    }

    #[test]
    fn manual_acceptance_can_use_temporary_meeting_tracks_without_a_saved_voice_policy() {
        let (_root, app, operation, mut current, mut candidate, audio, pcm, mut model) =
            automatic_fixture();
        model.tracks_only = true;
        candidate.voices[0].text = "changed words".into();
        assert!(
            VerifiedPair::prepare(&operation, &model, &current, &candidate, &audio, &pcm).is_none()
        );
        current.document.as_mut().unwrap().segments[2].separation_candidate =
            Some(Box::new(candidate.clone()));
        separation::accept(&mut current, "mix", EPISODE).unwrap();
        app.insert_job(current.clone());
        let mut state = Identity::begin(
            &model,
            &mut app.store(),
            &current,
            &candidate.original,
            EPISODE,
            &audio,
            candidate.speech_ranges.as_slice().try_into().unwrap(),
        )
        .unwrap()
        .unwrap();
        assert!(state.tracks_only && state.profiles.is_empty());
        complete(&app, &model, &mut state, &audio);
        let snapshot = Snapshot::load(&app.store(), &model, separation::MODEL).unwrap();
        let mut stored = app.store().get(&current.id, false).unwrap().unwrap();
        assert!(state.apply(&mut stored, &snapshot));
        assert_eq!(rows(&stored)[0].speaker, "speaker_1");
        assert_eq!(rows(&stored)[1].speaker, "speaker_0");
        assert_eq!(
            stored.extra["speaker_assignments"],
            current.extra["speaker_assignments"]
        );
    }

    #[test]
    fn only_verified_overlap_can_lose_words_and_both_solo_turns_must_survive_in_order() {
        use speakerdesk_core::{
            alignment,
            memo::sha256_hex,
            timing,
            timing_policy::{NANO, TIMING_UNIT_POLICY_ID},
        };
        let (_root, _app, operation, mut job, mut candidate, audio, pcm, model) =
            automatic_fixture();
        let row = &mut candidate.original;
        row.text = "Bring books instead. Yes please.".into();
        row.language = Some("en".into());
        row.rest.insert("start_sample".into(), json!(64000));
        row.rest.insert("end_sample".into(), json!(128000));
        row.speaker_activity = Some(
            json!({"audio_revision":0,"observed_end_sample":128000,"regions":[
            {"start_sample":64000,"end_sample":84000,"speakers":["speaker_1"]},
            {"start_sample":84000,"end_sample":108000,"speakers":["speaker_0","speaker_1"]},
            {"start_sample":108000,"end_sample":128000,"speakers":["speaker_0"]}]}),
        );
        let text = row.text.clone();
        let words:Vec<_>=timing::raw_units(&text,TIMING_UNIT_POLICY_ID).unwrap().into_iter()
            .zip([65000,73000,92000,113000,121000]).map(|(u,at)|json!({
                "text":u.text,"start_char":u.start_char,"end_char":u.end_char,"start_utf16":u.start_utf16,
                "end_utf16":u.end_utf16,"status":"aligned","start_sample":at,"end_sample":at+4400
            })).collect();
        let receipt = json!({
            "audio_anchor":{"start_sample":64000,"end_sample":128000},"audio_float32_sha256":alignment::pcm_sha256(&pcm),
            "raw_text":text,"text_sha256":sha256_hex(text.as_bytes()),"language":"en","status":"aligned","complete":true,
            "model_sha256":NANO.model_sha256,"provider_id":NANO.provider_id,"provider_identity_sha256":NANO.provider_identity_sha256,
            "normalization_policy_id":NANO.normalization,"timing_unit_policy_id":TIMING_UNIT_POLICY_ID,
            "frame_calibration_id":NANO.functional_policy_id,"score_calibration_id":NANO.functional_policy_id,"words":words
        });
        // Recognizing all voices together can invent words. When the whole
        // source overlaps, agreement on a majority is enough, but not a tie.
        let mut split = candidate.clone();
        split.original.speaker_activity = Some(
            json!({"audio_revision":0,"observed_end_sample":128000,
            "regions":[{"start_sample":64000,"end_sample":128000,"speakers":["speaker_0","speaker_1"]}]}),
        );
        alignment::attach(&mut split.original, receipt.clone());
        split.voices[0].text = "Bring books tomorrow morning.".into();
        split.voices[1].text = "Yes thank you.".into();
        assert!(automatic::usable(&split, &audio, &pcm));
        split.voices[1].text = "No thank you.".into();
        assert!(!automatic::usable(&split, &audio, &pcm));
        split.voices[1].text = "Yes thank you.".into();
        split.original.machine_revision = Some(8);
        assert!(!automatic::usable(&split, &audio, &pcm));

        for mode in [
            "verified",
            "stale",
            "hash",
            "untimed",
            "uncertain",
            "wrong_voice",
            "reordered",
            "all_swapped",
            "all_stale",
            "loss",
            "unrelated",
        ] {
            let mut candidate = candidate.clone();
            let mut timing = receipt.clone();
            candidate.voices[0].text = "Bring books tomorrow.".into();
            candidate.voices[1].text = "Yes please.".into();
            match mode {
                "all_swapped" | "all_stale" => {
                    candidate.voices[0].text = "Bring books instead.".into();
                    candidate.voices.swap(0, 1);
                }
                "wrong_voice" => candidate.voices.swap(0, 1),
                "reordered" => candidate.voices[0].text = "Books bring tomorrow.".into(),
                "loss" => candidate.voices[1].text = "Yes.".into(),
                "unrelated" => candidate.voices[0].text = "Completely different.".into(),
                "hash" => timing["audio_float32_sha256"] = json!(sha256_hex(b"different")),
                "uncertain" => timing["words"][2]["start_sample"] = json!(83500),
                "untimed" => {
                    timing["words"][2]["status"] = json!("unresolved");
                    timing["words"][2]["start_sample"] = Value::Null;
                    timing["words"][2]["end_sample"] = Value::Null;
                    timing["status"] = json!("partial");
                    timing["complete"] = json!(false);
                }
                _ => {}
            }
            alignment::attach(&mut candidate.original, timing);
            if matches!(mode, "stale" | "all_stale") {
                candidate.original.machine_revision = Some(8);
            }
            job.document.as_mut().unwrap().segments[2] = (*candidate.original).clone();
            candidate.source_key = separation::source_key(&job, &candidate.original);
            let result = VerifiedPair::prepare(&operation, &model, &job, &candidate, &audio, &pcm);
            assert_eq!(result.is_some(), mode == "verified", "{mode}");
        }
    }

    #[test]
    fn checked_separation_gates_report_typed_rejection_reasons() {
        let (_root, app, operation, job, candidate, audio, pcm, mut model) = automatic_fixture();

        let mut needs_review = candidate.clone();
        needs_review.voices[0].review = true;
        assert_eq!(
            automatic::check_usable(&needs_review, &audio, &pcm),
            Err(RejectionReason::VoiceNeedsReview)
        );

        let mut unreadable = candidate.clone();
        unreadable.voices[0].text = "Mixed \u{FFFD}".into();
        assert_eq!(
            automatic::check_usable(&unreadable, &audio, &pcm),
            Err(RejectionReason::UnreadableWords)
        );

        let mut dropped = candidate.clone();
        dropped.original.text = "mixed originals today".into();
        dropped.voices[0].text = "mixed".into();
        dropped.voices[1].text = "originals".into();
        assert_eq!(
            automatic::check_usable(&dropped, &audio, &pcm),
            Err(RejectionReason::WordCountDropped)
        );

        let mut insufficient = candidate.clone();
        insufficient.voices[0].text = "totally unrelated".into();
        insufficient.voices[1].text = "different words".into();
        assert_eq!(
            automatic::check_usable(&insufficient, &audio, &pcm),
            Err(RejectionReason::InsufficientWordOverlap)
        );

        let mut overlap = candidate.clone();
        overlap.voices[0].text = "mixed originals".into();
        overlap.voices[1].text = "mixed originals".into();
        assert_eq!(
            automatic::check_usable(&overlap, &audio, &pcm),
            Err(RejectionReason::CrossChannelWordOverlap)
        );

        let mut no_joint = candidate.clone();
        no_joint.speech_ranges[1].clear();
        assert_eq!(
            automatic::check_usable(&no_joint, &audio, &pcm),
            Err(RejectionReason::MixtureCorrelationOutOfRange)
        );

        let mut leaked_audio = audio.clone();
        leaked_audio.channels[1] = leaked_audio.channels[0].clone();
        assert_eq!(
            automatic::check_usable(&candidate, &leaked_audio, &pcm),
            Err(RejectionReason::CrossChannelAudioCorrelated)
        );

        model.qualified = false;
        assert_eq!(
            VerifiedPair::prepare_checked(&operation, &model, &job, &candidate, &audio, &pcm).err(),
            Some(RejectionReason::PolicyUnavailable)
        );
        model.qualified = true;

        app.store().set_recognition(false).unwrap();
        assert_eq!(
            VerifiedPair::prepare_checked(&operation, &model, &job, &candidate, &audio, &pcm).err(),
            Some(RejectionReason::VoiceRecognitionDisabled)
        );
        app.store().set_recognition(true).unwrap();

        let mut no_refs = job.clone();
        no_refs.document.as_mut().unwrap().segments.truncate(3);
        assert_eq!(
            VerifiedPair::prepare_checked(&operation, &model, &no_refs, &candidate, &audio, &pcm)
                .err(),
            Some(RejectionReason::InsufficientSoloReferences)
        );

        assert_eq!(
            VerifiedPair::prepare_checked(
                &operation,
                &model,
                &job,
                &candidate,
                &leaked_audio,
                &pcm
            )
            .err(),
            Some(RejectionReason::DistinctSpeechFailed)
        );

        operation.cancellation.cancel();
        assert_eq!(
            VerifiedPair::prepare_checked(&operation, &model, &job, &candidate, &audio, &pcm).err(),
            Some(RejectionReason::Cancelled)
        );
    }
}
