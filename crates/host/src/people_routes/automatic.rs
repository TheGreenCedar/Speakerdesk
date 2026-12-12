//! Optional identity checks share the transcript owner's serial model boundary.
use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
    sync::Mutex,
};

use super::{Catalog, HttpError, unix_now, voice_http};
use crate::routes::{ApplicationModels, OperationGuard};
use serde_json::json;
use speakerdesk_core::{
    audio::RecordingReader,
    document::{Job, Segment},
    live::SpeakerTracker,
    store::{JobStore, SqliteJobStore},
    voice::{self, RecognitionContext, VoiceProfile},
};

pub(crate) fn check_saved_voices(
    database: &Mutex<SqliteJobStore>,
    root: &Path,
    models: &dyn ApplicationModels,
    operation: &OperationGuard,
    published: &Job,
) {
    // Recording has already saved and published ready. This optional pass uses
    // the parent's serial model connection; nothing waits to display the words.
    if published.kind == speakerdesk_core::document::JobKind::Meeting {
        reconcile_finished(database, root, models, operation, published);
        crate::routes::refinement::finish_turns(operation, models);
    }
    let mut checks = Checks::new(false);
    loop {
        match checks.step(database, root, models, operation, published) {
            Ok(true) => {}
            Ok(false) => break,
            Err(error) => {
                tracing::warn!(message = %error, "automatic voice checks did not complete");
                checks.interrupt(&mut database.lock().expect("store"));
                break;
            }
        }
    }
}

fn reconcile_finished(
    database: &Mutex<SqliteJobStore>,
    root: &Path,
    models: &dyn ApplicationModels,
    operation: &OperationGuard,
    published: &Job,
) {
    let Some(worker) = models.live_models(&operation.cancellation) else {
        return;
    };
    let open = |row: &Segment| source_reader(root, published, row);
    let mut consent = None;
    let result = SpeakerTracker::finish(&worker, published, open).and_then(|tracks| {
        let Some(policy) = models.meeting_track_policy().filter(|_| tracks.is_none()) else {
            return Ok(tracks);
        };
        let store = database.lock().expect("store");
        let Some(generation) = recognition_generation(&store) else {
            return Ok(None);
        };
        consent = Some(generation);
        drop(store);
        speakerdesk_core::live::aliases::reconcile(&worker, published, &policy, open)
    });
    let document = match result {
        Ok(Some(document)) => document,
        Ok(None) => return,
        Err(error) => {
            tracing::warn!(%error,"retaining live speaker observations");
            return;
        }
    };
    let mut store = database.lock().expect("store");
    if consent.is_some() && recognition_generation(&store) != consent {
        return;
    }
    if let Err(error) = publish_tracks(&mut store, operation, published, document) {
        tracing::warn!(message=%error.message,"retaining current speaker assignments");
    }
}

fn recognition_generation(store: &SqliteJobStore) -> Option<Option<String>> {
    if store.preference("voice_recognition").ok()?.as_deref() == Some("false") {
        return None;
    }
    store.preference("voice_recognition_generation").ok()
}

fn source_reader(root: &Path, job: &Job, row: &Segment) -> Option<RecordingReader> {
    let path = crate::native::passage_recording_path(root, job, row).ok()?;
    RecordingReader::open(path).ok()
}

// Duration checkpoints run independently of transcript revisions. A newer
// recorded suffix cannot invalidate evidence from an unchanged prefix.
fn same_snapshot(current: &Job, published: &Job) -> bool {
    if current == published {
        return true;
    }
    if published.status != "recording" || current.duration <= published.duration {
        return false;
    }
    let mut progress = published.clone();
    progress.duration = current.duration;
    progress.updated = current.updated;
    current == &progress
}

pub(super) fn publish_tracks(
    database: &mut SqliteJobStore,
    operation: &OperationGuard,
    published: &Job,
    document: speakerdesk_core::document::Document,
) -> Result<Job, HttpError> {
    database
        .update_job(&published.id, |current| {
            if !operation.current(current) || !same_snapshot(current, published) {
                return Err(voice_http::conflict(
                    "Meeting changed during speaker analysis.",
                ));
            }
            if current.status == "ready"
                && let Some(completed) = current
                    .extra
                    .get_mut("rolling_refinement")
                    .and_then(|p| p.get_mut("completed"))
                    .and_then(serde_json::Value::as_object_mut)
                && let Some(previous) = &published.document
            {
                for (old, new) in previous.segments.iter().zip(&document.segments) {
                    if old.id == new.id
                        && old != new
                        && let Some(version) = completed.get_mut(&old.id)
                        && version.as_str() == Some(&speakerdesk_core::live::segment_version(old))
                    {
                        *version = json!(speakerdesk_core::live::segment_version(new));
                    }
                }
            }
            current.document = Some(document);
            let generation = current
                .extra
                .get("language_context_generation")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            current.extra.insert(
                "language_context_generation".into(),
                json!(
                    generation
                        .checked_add(1)
                        .ok_or_else(|| voice_http::conflict(
                            "Language context generation exhausted."
                        ))?
                ),
            );
            Ok(())
        })?
        .map(|(job, ())| job)
        .ok_or_else(super::not_found)
}

// Only this operation can revisit an unconfirmed automatic decision. These
// receipts contain source coordinates and a person id, never voice vectors.
#[derive(Clone)]
pub(crate) struct Watch {
    check: voice::ScheduledCheck,
    person: String,
    original_label: String,
    through: f64,
}

// The capture owner hands unfinished checks to the post-Stop worker. Both
// belong to this one operation. Nothing reusable survives its release.
pub(crate) type VoiceWatches = std::sync::Arc<Mutex<BTreeMap<String, Watch>>>;

impl Watch {
    fn current(&self, job: &Job) -> bool {
        let track = &self.check.track_id;
        let Some(assignment) = voice_http::assignment(job, track) else {
            return false;
        };
        let Some(check) = job.extra.get("voice_checks").and_then(|c| c.get(track)) else {
            return false;
        };
        check["id"] == self.check.check_id
            && check["status"] == voice::CHECK_MATCHED
            && check["manual"] == false
            && check["attempt_key"] == attempt_key(job, &self.check)
            && assignment["source"] == voice::SOURCE_AUTOMATIC_VOICE
            && assignment["person_id"] == self.person
            && assignment["confirmed"] == false
            && job
                .document
                .as_ref()
                .and_then(|doc| doc.speakers.get(track))
                .map(String::as_str)
                == assignment["name"].as_str()
    }
}

struct Pending {
    watch: Option<Watch>,
    first: Option<(Vec<voice::VoiceClip>, voice::VoiceMatch)>,
    original: Job,
    scheduled: voice::ScheduledCheck,
    profiles: Vec<VoiceProfile>,
    vectors: Vec<Vec<f64>>,
    failed: bool,
}

impl Pending {
    // This can only veto an earlier, fully qualified match. A marginal
    // sample alone is not proof that a speaker changed. A different match
    // or a pair far below the original person's threshold is a conflict.
    fn contradicts(&self, person: &str, matched: Option<&voice::VoiceMatch>) -> bool {
        if let Some(found) = matched {
            return found.person_id != person;
        }
        let policy = &self.scheduled.calibration;
        voice::rank_matches(&policy.model, &self.vectors, &self.profiles)
            .ok()
            .and_then(|scores| scores.into_iter().find(|(_, _, p)| p.person_id == person))
            .is_none_or(|(score, _, _)| score + policy.margin < policy.threshold)
    }

    // Reconsider only a clear first choice whose average passes but one
    // individual sample falls short. Ties and unrelated voices stay unknown.
    fn weak_candidate(&self) -> Option<String> {
        let policy = &self.scheduled.calibration;
        let scores = voice::rank_matches(&policy.model, &self.vectors, &self.profiles).ok()?;
        let (mean, minimum, first) = scores.first()?;
        let second = scores.get(1).map_or(0., |s| s.0);
        (*mean >= policy.threshold && *minimum < policy.threshold && mean - second >= policy.margin)
            .then(|| first.person_id.clone())
    }
}

/// Saved operations select a batch of checks from one snapshot.
/// These IDs contain no audio or tasks; live discovery never uses this batch.
struct SavedPlan {
    original: Job,
    profiles: Vec<VoiceProfile>,
    checks: VecDeque<voice::ScheduledCheck>,
}
/// One selected track; each step embeds at most one stable solo crop. No audio queue.
#[derive(Default)]
pub(crate) struct Checks {
    tracks: SpeakerTracker,
    live: bool,
    changed: bool,
    pending: Option<Pending>,
    child_failure: Option<speakerdesk_core::error::ChildError>,
    saved: Option<SavedPlan>,
    // A weak first pair can request corroboration, never assign a name.
    // Only this operation remembers its candidate, with no stored voice data.
    rechecks: BTreeMap<String, (voice::ScheduledCheck, String)>,
}
impl Checks {
    pub(crate) fn new(live: bool) -> Self {
        Self {
            live,
            changed: true,
            ..Default::default()
        }
    }

    // Idle continuation on the same capture worker. A cooperative child
    // yields to incoming audio and controls before every neural request.
    pub(crate) fn step_tracks(
        &mut self,
        app: &crate::routes::AppState,
        operation: &OperationGuard,
        job: &Job,
        models: &impl speakerdesk_core::models::Models,
    ) -> Result<(bool, Option<Job>), speakerdesk_core::live::LiveError> {
        if !operation.current(job) || !matches!(job.status.as_str(), "recording" | "paused") {
            return Ok((false, None));
        }
        let (progress, proposal) = self
            .tracks
            .step(models, job, |row| source_reader(app.data_dir(), job, row))?;
        let accepted = proposal
            .and_then(|document| publish_tracks(&mut app.store(), operation, job, document).ok());
        Ok((progress, accepted))
    }

    pub(crate) fn pending(&self) -> bool {
        self.pending.is_some()
    }
    pub(crate) fn changed(&mut self) {
        self.changed = true;
    }
    pub(crate) fn interrupt(&mut self, store: &mut SqliteJobStore) {
        self.rechecks.clear();
        if let Some(p) = self.pending.take() {
            interrupt_check(store, &p.original, &p.scheduled);
        }
        if let Some(plan) = &mut self.saved {
            for check in plan.checks.drain(..) {
                interrupt_check(store, &plan.original, &check);
            }
        }
    }
    pub(crate) fn step(
        &mut self,
        database: &Mutex<SqliteJobStore>,
        root: &Path,
        models: &dyn ApplicationModels,
        operation: &OperationGuard,
        published: &Job,
    ) -> Result<bool, speakerdesk_core::live::LiveError> {
        self.advance(database, root, models, operation, published)
            .map_err(|e| {
                self.child_failure.take().map_or(
                    speakerdesk_core::live::LiveError::Detail(e.message),
                    speakerdesk_core::live::LiveError::Child,
                )
            })
    }
    fn advance(
        &mut self,
        database: &Mutex<SqliteJobStore>,
        root: &Path,
        models: &dyn ApplicationModels,
        operation: &OperationGuard,
        published: &Job,
    ) -> Result<bool, HttpError> {
        let Some(policy) = models.voice_policy() else {
            self.interrupt(&mut database.lock().expect("store"));
            return Ok(false);
        };
        if self.pending.is_none()
            && let Some(plan) = &mut self.saved
            && let Some(scheduled) = plan.checks.pop_front()
        {
            self.pending = Some(Pending {
                first: None,
                watch: None,
                original: plan.original.clone(),
                scheduled,
                profiles: plan.profiles.clone(),
                vectors: Vec::new(),
                failed: false,
            });
        }
        if self.pending.is_none() {
            if !self.changed {
                return Ok(false);
            }
            self.saved = None;
            self.changed = false;
            let mut store = database.lock().expect("store");
            let Some(job) = store.get(&published.id, false)? else {
                return Ok(false);
            };
            if !operation.current(&job) {
                return Ok(false);
            }
            let catalog = Catalog::load(&store, Some(policy.clone()))?;
            let profiles: Vec<VoiceProfile> = catalog
                .profiles
                .values()
                .filter_map(|value| serde_json::from_value(value.clone()).ok())
                .collect();
            let mut meeting = voice_http::meeting(&job)?;
            let enabled = store.preference("voice_recognition")?.as_deref() != Some("false");
            if enabled {
                // New speech can reuse a previously recognized channel. Recheck
                // in the serial worker, yielding between every pair of requests.
                for (track, watch) in operation.voice_watches.lock().expect("voice checks").iter() {
                    if watch.check.calibration != policy
                        || !watch.current(&job)
                        || !voice::live_clips_current(&meeting, &watch.check.clips)
                    {
                        continue;
                    }
                    let clips = voice::following_clips(
                        &meeting,
                        track,
                        policy.minimum_clips,
                        watch.through,
                        self.live,
                    );
                    if clips.is_empty() {
                        continue;
                    }
                    self.pending = Some(Pending {
                        original: job,
                        scheduled: voice::ScheduledCheck {
                            clips,
                            ..watch.check.clone()
                        },
                        profiles,
                        vectors: vec![],
                        failed: false,
                        first: None,
                        watch: Some(watch.clone()),
                    });
                    return Ok(true);
                }
            }
            // A manual decision is final. A miss needs fresh evidence.
            meeting.speakers.retain(|track, _| {
                voice_http::assignment(&job, track).is_none()
                    && job
                        .extra
                        .get("voice_checks")
                        .and_then(|c| c.get(track))
                        .is_none_or(|check| {
                            check["manual"] == false
                                && match check["status"].as_str() {
                                    Some(voice::CHECK_UNKNOWN) => self.rechecks.contains_key(track),
                                    Some(voice::CHECK_CANCELLED | voice::CHECK_UNAVAILABLE) => {
                                        self.live
                                    }
                                    _ => false,
                                }
                        })
            });
            let context = RecognitionContext {
                closed: false,
                preference_enabled: enabled,
                audio_available: true,
                execution_allowed: true,
                model: Some(&policy.model),
                calibration: Some(&policy),
                profiles: &profiles,
                people: &catalog.people,
            };
            let planned = if self.live {
                voice::plan_live_checks(&meeting, &context, None)
            } else {
                voice::plan_checks(&meeting, &context, None)
            };
            let planned = planned
                .into_iter()
                .filter_map(|mut check| {
                    let old = job
                        .extra
                        .get("voice_checks")
                        .and_then(|v| v.get(&check.track_id));
                    if let Some(old) = old {
                        if old["status"] == voice::CHECK_UNKNOWN {
                            let (first, _) = self.rechecks.get(&check.track_id)?;
                            // Two later, finalized samples. An extension of the same
                            // open passage cannot count as independent evidence.
                            let n = policy.minimum_clips;
                            let mut clips =
                                voice::automatic_clips(&meeting, &check.track_id, 2 * n);
                            if clips.len() != 2 * n
                                || old["id"] != first.check_id
                                || check.profile_versions != first.profile_versions
                                || check.calibration != first.calibration
                                || old["attempt_key"] != attempt_key(&job, first)
                                || first.clips.last()?.end > clips[n].start
                                || !voice::live_clips_current(&meeting, &first.clips)
                            {
                                return None;
                            }
                            check.clips = clips.split_off(n);
                        }
                        if old["attempt_key"] == attempt_key(&job, &check) {
                            return None;
                        }
                    }
                    Some(check)
                })
                .take(if self.live { 1 } else { usize::MAX })
                .collect();
            let mut scheduled: VecDeque<_> =
                voice::commit_plan(&mut meeting, planned, super::new_id).into();
            if scheduled.is_empty() {
                return Ok(false);
            }
            let (original, ()) = store
                .update_job(&job.id, |current| {
                    let checks = current
                        .extra
                        .entry("voice_checks")
                        .or_insert_with(|| json!({}))
                        .as_object_mut()
                        .ok_or_else(|| voice_http::conflict("Stored voice checks are invalid"))?;
                    for check in &scheduled {
                        checks.insert(check.track_id.clone(), json!({"id":check.check_id,"status":"checking",
                            "model":check.model,"clips":check.clips,"manual":false,"attempt_key":attempt_key(&job, check)}));
                    }
                    Ok::<_, HttpError>(())
                })?
                .ok_or_else(super::not_found)?;
            let check = scheduled.pop_front().expect("selected check");
            if !self.live {
                self.saved = Some(SavedPlan {
                    original: original.clone(),
                    profiles: profiles.clone(),
                    checks: scheduled,
                });
            }
            self.pending = Some(Pending {
                first: None,
                watch: None,
                original,
                scheduled: check,
                profiles,
                vectors: Vec::new(),
                failed: false,
            });
            self.changed = self.live; // Live discovery selects one track at a time.
        }
        let p = self.pending.as_mut().expect("selected track");
        let track = &p.scheduled.track_id;
        let fresh = {
            let store = database.lock().expect("store");
            let Some(current) = store.get(&p.original.id, false)? else {
                self.pending = None;
                return Ok(true);
            };
            operation.current(&current)
                && match &p.watch {
                    Some(watch) => watch.current(&current),
                    None => {
                        voice_http::pending_check(&current, track, &p.scheduled.check_id)
                            && voice_http::assignment(&current, track).is_none()
                    }
                }
                && store.preference("voice_recognition")?.as_deref() != Some("false")
                && profile_versions_match(&store, &p.scheduled)?
                && policy == p.scheduled.calibration
                && selected_audio_unchanged(self.live, &current, &p.original, &p.scheduled.clips)?
        };
        if fresh && !p.failed && p.vectors.len() < p.scheduled.clips.len() {
            // The one-clip helper retains model identity, cleanliness and dimension checks.
            let clip = &p.scheduled.clips[p.vectors.len()];
            let embedded = if self.live {
                let path = voice_http::clip_recording_path(root, &p.original, clip)?;
                let pcm = speakerdesk_core::audio::read_pcm16_range(path, clip.start, clip.end)
                    .map_err(|e| voice_http::conflict(e.to_string()))?;
                let embedding = match models.embed_live_voice(&pcm, &operation.cancellation) {
                    Ok(embedding) => Ok(embedding),
                    Err(error) => {
                        if matches!(
                            error,
                            speakerdesk_core::error::ChildError::ProcessLost { .. }
                                | speakerdesk_core::error::ChildError::Timeout
                                | speakerdesk_core::error::ChildError::Cancelled
                        ) {
                            self.child_failure = Some(error);
                            return Err(voice_http::conflict("Live voice child stopped."));
                        }
                        Err(voice_http::conflict(error.to_string()))
                    }
                };
                embedding.and_then(|embedding| {
                    if embedding.model != policy.model || !embedding.clip.clean {
                        return Err(voice_http::conflict(
                            "Voice embedding identity or solo audio changed.",
                        ));
                    }
                    voice::normalized(&embedding.clip.vector, policy.model.dimension)
                        .map(|v| vec![v])
                        .map_err(voice_http::voice_error)
                })
            } else {
                voice_http::embeddings(
                    models,
                    root,
                    &p.original,
                    &policy,
                    std::slice::from_ref(clip),
                    &operation.cancellation,
                )
            };
            match embedded {
                Ok(mut vectors) => p.vectors.push(vectors.pop().expect("one clip")),
                Err(_) => p.failed = true,
            }
            // Return to live audio even after the final embedding; publication rechecks
            // preferences, profile forget/version races and the current crop ownership.
            return Ok(true);
        }
        let mut p = self.pending.take().expect("selected track");
        let track = &p.scheduled.track_id;
        let prior = self.rechecks.get(track);
        let mut matched = if fresh && !p.failed {
            voice::propose_match(&policy.model, &policy, &p.vectors, &p.profiles)
                .ok()
                .flatten()
                .filter(|m| {
                    p.first.is_some()
                        || prior
                            .as_ref()
                            .is_none_or(|(_, person)| *person == m.person_id)
                })
        } else {
            None
        };
        let through = p.scheduled.clips.last().expect("selected clips").end;
        if let Some(mut watch) = p.watch.take() {
            operation
                .voice_watches
                .lock()
                .expect("voice checks")
                .remove(track);
            self.changed = true;
            if !fresh || p.failed {
                return Ok(true);
            }
            if !p.contradicts(&watch.person, matched.as_ref()) {
                watch.through = through;
                operation
                    .voice_watches
                    .lock()
                    .expect("voice checks")
                    .insert(track.clone(), watch);
                return Ok(true);
            }
            // Withhold a disputed name. Never move a manual link or infer a
            // replacement person from one conflicting stretch of speech.
            let mut store = database.lock().expect("store");
            if store.preference("voice_recognition")?.as_deref() != Some("false")
                && profile_versions_match(&store, &p.scheduled)?
            {
                store.update_job(&p.original.id, |current| {
                    if operation.current(current)
                        && watch.current(current)
                        && selected_audio_unchanged(true, current, &p.original, &p.scheduled.clips)?
                        && selected_audio_unchanged(true, current, &p.original, &watch.check.clips)?
                    {
                        current
                            .extra
                            .get_mut("speaker_assignments")
                            .and_then(|v| v.as_object_mut())
                            .expect("automatic assignment")
                            .remove(track);
                        current
                            .extra
                            .get_mut("voice_checks")
                            .expect("automatic check")[track]["status"] =
                            json!(voice::CHECK_UNKNOWN);
                        current
                            .document
                            .as_mut()
                            .expect("local transcript")
                            .speakers
                            .insert(track.clone(), watch.original_label);
                    }
                    Ok::<_, HttpError>(())
                })?;
            }
            return Ok(true);
        }
        // Only the first qualifying pair can supply a name. Check subsequent
        // independent samples for contradictions before exposing it.
        if let Some((_, first)) = &p.first {
            matched = (fresh && !p.failed && !p.contradicts(&first.person_id, matched.as_ref()))
                .then(|| first.clone());
        }
        if let Some(candidate) = matched.as_ref() {
            let meeting = voice_http::meeting(&p.original)?;
            let clips =
                voice::following_clips(&meeting, track, policy.minimum_clips, through, self.live);
            if !clips.is_empty() {
                p.first
                    .get_or_insert_with(|| (p.scheduled.clips.clone(), candidate.clone()));
                p.scheduled.clips = clips;
                p.vectors.clear();
                self.pending = Some(p);
                return Ok(true);
            }
        }
        let prior = self.rechecks.remove(track);
        let reconsider =
            (prior.is_none() && p.first.is_none() && fresh && !p.failed && matched.is_none())
                .then(|| p.weak_candidate())
                .flatten();
        if let Some((clips, _)) = p.first {
            p.scheduled.clips = clips;
        }
        let outcome = voice::CheckOutcome {
            failed: p.failed,
            matched,
        };
        let mut store = database.lock().expect("store");
        let catalog = Catalog::load(&store, Some(policy.clone()))?;
        let profiles: Vec<VoiceProfile> = catalog
            .profiles
            .values()
            .filter_map(|v| serde_json::from_value(v.clone()).ok())
            .collect();
        let enabled = store.preference("voice_recognition")?.as_deref() != Some("false");
        store.update_job(&p.original.id, |current| {
            if !voice_http::pending_check(current, track, &p.scheduled.check_id) { return Ok(()) }
            let mut meeting = voice_http::meeting(current)?;
            meeting.checks.insert(track.clone(), voice::VoiceCheck { id: p.scheduled.check_id.clone(),
                status: voice::CHECK_CHECKING.into(), checked_at: None, model: p.scheduled.model.clone(), clips: p.scheduled.clips.clone() });
            let still_fresh = fresh && operation.current(current) && voice_http::assignment(current, track).is_none()
                && prior.as_ref().is_none_or(|(first, _)| voice::live_clips_current(&meeting, &first.clips))
                && selected_audio_unchanged(self.live, current, &p.original, &p.scheduled.clips)?;
            let context = RecognitionContext { closed: false, preference_enabled: enabled && still_fresh,
                audio_available: true, execution_allowed: true, model: Some(&policy.model), calibration: Some(&policy), profiles: &profiles, people: &catalog.people };
            let now = unix_now();
            if self.live {
                voice::apply_live_check(&mut meeting, &p.scheduled, &context, &outcome, now);
            } else {
                voice::apply_check(&mut meeting, &p.scheduled, &context, &outcome, now);
            }
            let check = &meeting.checks[track];
            if check.status == voice::CHECK_UNKNOWN && let Some(person) = reconsider {
                self.rechecks.insert(track.clone(), (p.scheduled.clone(), person));
                self.changed = true;
            }
            let saved = &mut current.extra.get_mut("voice_checks").expect("pending check")[track];
            saved["status"] = json!(check.status); saved["checked_at"] = json!(now);
            if let Some(assignment) = meeting.assignments.get(track) {
                let matched = outcome.matched.as_ref().expect("matched assignment");
                let assignments = current.extra.entry("speaker_assignments").or_insert_with(|| json!({})).as_object_mut()
                    .ok_or_else(|| voice_http::conflict("Stored assignments are invalid"))?;
                assignments.insert(track.clone(), json!({"person_id":assignment.person_id,"meeting_id":assignment.meeting_id,"track_id":track,
                    "name":assignment.name,"source":assignment.source,"confirmed":false,"assigned_at":now,
                    "evidence":{"clips":p.scheduled.clips,"match":{"person_id":matched.person_id,"profile_version":matched.profile_version,
                        "score":matched.score,"margin":matched.margin,"model":matched.model,"calibration":voice_http::policy_json(&policy)}}}));
                let speakers = &mut current.document.as_mut().expect("local transcript").speakers;
                if self.live {
                    operation.voice_watches.lock().expect("voice checks").insert(track.clone(), Watch {
                        check: p.scheduled.clone(), person: matched.person_id.clone(),
                        original_label: speakers[track].clone(), through
                    });
                }
                speakers.insert(track.clone(), assignment.name.clone());
            }
            Ok::<_, HttpError>(())
        })?;
        Ok(true)
    }
}

fn profile_versions_match(
    store: &SqliteJobStore,
    scheduled: &voice::ScheduledCheck,
) -> Result<bool, HttpError> {
    Ok(store
        .voice_profiles()?
        .values()
        .filter_map(|v| serde_json::from_value::<VoiceProfile>(v.clone()).ok())
        .filter(|profile| profile.model == scheduled.model)
        .map(|profile| (profile.person_id, profile.version))
        .collect::<std::collections::BTreeSet<_>>()
        == scheduled.profile_versions.iter().cloned().collect())
}

fn interrupt_check(store: &mut SqliteJobStore, original: &Job, check: &voice::ScheduledCheck) {
    let _ = store.update_job(&original.id, |job| {
        if voice_http::pending_check(job, &check.track_id, &check.check_id) {
            job.extra.get_mut("voice_checks").expect("pending check")[&check.track_id]["status"] =
                json!("cancelled");
        }
        Ok::<_, HttpError>(())
    });
}

fn selected_audio_unchanged(
    live: bool,
    current: &Job,
    original: &Job,
    clips: &[voice::VoiceClip],
) -> Result<bool, HttpError> {
    if !live {
        return voice_http::selected_audio_unchanged(current, original, clips);
    }
    // Capture may append audio to an open row. The selected solo prefix must still
    // exist with the same source binding and observed ownership; job duration and
    // the row's growing audio_revision are not identities of that immutable prefix.
    let current_meeting = voice_http::meeting(current)?;
    let original_meeting = voice_http::meeting(original)?;
    Ok(current.id == original.id && current.source_file == original.source_file
        && ["legacy_media_root", "audio_revision", "capture_source_catalog", "sources"].iter().all(|key| current.extra.get(*key) == original.extra.get(*key))
        && voice::live_clips_current(&current_meeting, clips) && voice::live_clips_current(&original_meeting, clips)
        && clips.iter().all(|clip| {
            let old = original.document.as_ref().and_then(|d| d.segments.iter().find(|s| s.id == clip.segment_id));
            let new = current.document.as_ref().and_then(|d| d.segments.iter().find(|s| s.id == clip.segment_id));
            matches!((old,new),(Some(old),Some(new)) if old.capture_source == new.capture_source
                && old.canonical_utterance_id == new.canonical_utterance_id && old.separation == new.separation)
        }))
}

fn attempt_key(job: &Job, check: &voice::ScheduledCheck) -> String {
    let source = json!({"source_file":job.source_file,"legacy_media_root":job.extra.get("legacy_media_root"),
        "audio_revision":job.extra.get("audio_revision"),"sources":job.extra.get("sources"),
        "catalog":job.extra.get("capture_source_catalog"),"child":job.extra.get("live_stream_generation"),
        "clips":check.clips,"profiles":check.profile_versions,"policy":voice_http::policy_json(&check.calibration)});
    speakerdesk_core::memo::sha256_hex(
        &serde_json::to_vec(&source).expect("check source serializes"),
    )
}

#[cfg(test)]
#[test]
fn growing_audio_allows_publication_without_losing_newer_clock_or_edits() {
    use crate::routes::AppState;
    let root = tempfile::tempdir().unwrap();
    let app = AppState::open(root.path()).unwrap();
    let mut job: Job = serde_json::from_value(json!({
        "id":"f".repeat(32),"kind":"meeting","name":"Room","status":"recording",
        "created":1.,"updated":1.,"source_file":"audio.wav","duration":120.,"sources":["microphone"],
        "document":{"schema_version":1,"speakers":{"speaker_0":"Speaker 1"},"segments":[]}
    })).unwrap();
    let mut store = app.store();
    let operation = app.begin_recording_operation(&mut store, &mut job).unwrap();
    let initial = store.get(&job.id, false).unwrap().unwrap();
    let mut replacement = initial.document.clone().unwrap();
    replacement
        .speakers
        .insert("speaker_8".into(), "Speaker 9".into());
    store.checkpoint_duration(&job.id, 121.).unwrap();
    let updated = publish_tracks(&mut store, &operation, &initial, replacement.clone())
        .unwrap_or_else(|error| panic!("{}", error.message));
    assert_eq!(updated.duration, Some(121.));
    assert_eq!(updated.extra["language_context_generation"], 1);
    let mut renamed = updated.clone();
    renamed
        .document
        .as_mut()
        .unwrap()
        .speakers
        .insert("speaker_8".into(), "Ada".into());
    store.put(&renamed, None).unwrap();
    store.checkpoint_duration(&job.id, 123.).unwrap();
    assert!(publish_tracks(&mut store, &operation, &updated, replacement).is_err());
    let saved = store.get(&job.id, false).unwrap().unwrap();
    drop(store);
    assert_eq!(saved.duration, Some(123.));
    assert_eq!(saved.document.unwrap().speakers["speaker_8"], "Ada");
}
