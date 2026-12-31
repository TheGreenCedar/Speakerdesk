//! Saved overlap work uses the existing serial worker and transactional job owner.
use super::*;
use speakerdesk_core::{
    document::Segment,
    separation::{self as domain, Candidate},
};

const RETAINED: &str = "Voice separation stopped. Existing words and audio are retained.";

#[derive(Deserialize)]
struct Begin {
    revision: i64,
    segment_id: String,
    voices: Option<u8>,
}

pub(super) async fn begin(
    State(app): State<AppState>,
    AxumPath(jid): AxumPath<String>,
    body: Bytes,
) -> Response {
    blocking(move || match start(&app, &jid, &body) {
        Ok(job) => (StatusCode::ACCEPTED, Json(stored_job_json(&job))).into_response(),
        Err(error) => from_api(error),
    })
    .await
}

fn start(app: &AppState, jid: &str, body: &[u8]) -> Result<Job, ApiError> {
    let request: Begin = serde_json::from_slice(body)
        .map_err(|_| ApiError::new(400, "Choose a saved passage to separate."))?;
    let id = require_job_id(jid)?;
    let lease = app
        .admission
        .lease(Activity::Refinement)
        .map_err(|e| ApiError::new(409, e.message()))?;
    let mut store = app.store();
    let mut job = load_job(&store, &id, false)?;
    if request.revision != job.revision || meeting_id(&app.shared).is_some() {
        return Err(ApiError::new(
            409,
            "The recording changed or capture is still active. Save and try again.",
        ));
    }
    let segment = job
        .document
        .as_ref()
        .and_then(|d| d.segments.iter().find(|s| s.id == request.segment_id))
        .cloned()
        .ok_or_else(|| ApiError::new(404, NOT_FOUND))?;
    let model = match request.voices {
        None => domain::eligible(&job, &segment)?,
        Some(3) => domain::select_model(&job, &segment, true)?,
        _ => {
            return Err(ApiError::new(
                400,
                "Choose automatic separation or three voices.",
            ));
        }
    };
    if !separation_identity::replaceable(&segment) {
        return Err(ApiError::new(
            409,
            "Separate an unchanged original passage with transcript text.",
        ));
    }
    crate::native::passage_recording_path(app.data_dir(), &job, &segment)
        .map_err(|_| ApiError::new(409, "The original passage audio is unavailable."))?;
    let episode = random_hex(16).map_err(|error| store_error(&error))?;
    job.extra.remove("separation_error");
    job.extra.remove("separation_error_segment_id");
    job.extra.insert("passage_separation".into(),json!({"id":episode,"segment_id":segment.id,"model":model,"phase":"Separating voices and transcribing each estimate…"}));
    job.message = "Separating overlapping voices. Your original words remain editable.".into();
    job.revision += 1;
    job.updated = unix_now();
    let operation = app.begin_refinement_operation(&mut store, &mut job)?;
    drop(store);
    let reply = job.clone();
    let models = app.models();
    app.worker.enqueue(move || {
        let _lease = lease;
        execute(
            &operation,
            models.as_ref(),
            &job,
            &segment,
            &episode,
            &mut Default::default(),
            false,
            None,
        );
        passage_timing::after_separation(&operation, models.as_ref());
    });
    Ok(reply)
}

fn unattempted(job: &Job, segment: &Segment) -> bool {
    let Ok(model) = domain::eligible(job, segment) else {
        return false;
    };
    separation_identity::replaceable(segment)
        && job
            .extra
            .get("separation_attempts")
            .and_then(|attempts| attempts.get(&segment.id))
            .and_then(|attempts| attempts.get(domain::source_key(job, segment)))
            .and_then(Value::as_str)
            != Some(model)
}

/// A saved operation's successor rechecks admission and current source at dequeue time.
pub(super) fn automatic(
    shared: &Arc<Shared>,
    admission: &UpdateAdmission,
    id: &JobId,
    predecessor_generation: u64,
) {
    let models = shared.models.lock().expect("models").clone();
    if !models.separation_available() {
        return;
    }
    let Ok(_lease) = admission.lease(Activity::Refinement) else {
        return;
    };
    let mut store = shared.store.lock().expect("store");
    let Ok(Some(mut job)) = store.get(id, false) else {
        return;
    };
    if job.status != "ready"
        || job.extra.contains_key("passage_separation")
        || job
            .extra
            .get("operation_generation")
            .and_then(Value::as_u64)
            != Some(predecessor_generation)
    {
        return;
    }
    let ids = pending_ids(&job);
    if ids.is_empty() {
        return;
    }
    let Ok(operation) = begin_operation(
        shared,
        admission,
        &mut store,
        &mut job,
        Activity::Refinement,
    ) else {
        return;
    };
    drop(store);
    run_passages(&operation, models.as_ref(), ids);
}

fn pending_ids(job: &Job) -> Vec<String> {
    job.document
        .iter()
        .flat_map(|document| &document.segments)
        .filter(|segment| unattempted(job, segment))
        .map(|segment| segment.id.clone())
        .collect()
}

/// Retain the recording's single operation until every final passage is checked.
/// This avoids an idle gap in which another job can displace the saved work.
pub(crate) fn finish_meeting(operation: &OperationGuard, models: &dyn ApplicationModels) {
    if !models.separation_available() || operation.cancellation.is_cancelled() {
        return;
    }
    let Ok(Some(job)) = operation
        .shared
        .store
        .lock()
        .expect("store")
        .get(&operation.id, false)
    else {
        return;
    };
    if operation.current(&job)
        && job.status == "ready"
        && job.kind == JobKind::Meeting
        && !job.extra.contains_key("passage_separation")
        && job
            .extra
            .get("refinement_status")
            .is_none_or(|v| v != "paused")
    {
        run_passages(operation, models, pending_ids(&job));
    }
}

fn run_passages(operation: &OperationGuard, models: &dyn ApplicationModels, ids: Vec<String>) {
    let shared = &operation.shared;
    let id = &operation.id;
    if ids.is_empty() {
        return;
    }
    let mut vectors = separation_identity::SoloVectors::default();
    let mut prior_message: Option<String> = None;
    let mut separated_count = 0usize;
    for segment_id in ids {
        if operation.cancellation.is_cancelled() {
            break;
        }
        let episode = match random_hex(16) {
            Ok(episode) => episode,
            Err(error) => {
                tracing::error!(%error, "cannot identify automatic separation operation");
                break;
            }
        };
        let started = shared.store.lock().expect("store").update_job(id, |job| {
            if !operation.current(job) {
                return Err(ApiError::new(409, "Separation was superseded."));
            }
            let segment = job
                .document
                .as_ref()
                .and_then(|document| document.segments.iter().find(|segment| segment.id == segment_id))
                .filter(|segment| unattempted(job, segment))
                .cloned()
                .ok_or_else(|| ApiError::new(409, "The passage no longer needs automatic separation."))?;
            let model=domain::eligible(job,&segment)?;
            let source_key = domain::source_key(job, &segment);
            let captured_message = prior_message.clone().unwrap_or_else(|| job.message.clone());
            job.extra
                .entry("separation_attempts")
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .expect("owned attempt map")
                .entry(segment.id.clone())
                .or_insert_with(|| json!({}))[&source_key] = json!(model);
            job.extra.remove("separation_error");
            job.extra.remove("separation_error_segment_id");
            job.extra.insert("passage_separation".into(), json!({"id":episode,"segment_id":segment.id,"model":model,"phase":"Separating voices and transcribing each estimate…"}));
            job.message = "Separating overlapping voices. Your original words remain editable.".into();
            Ok::<_, ApiError>((segment, captured_message))
        });
        let Ok(Some((original, (segment, captured_message)))) = started else {
            continue;
        };
        prior_message.get_or_insert(captured_message);
        let fallback = if separated_count > 0 {
            "Separated voices saved."
        } else {
            prior_message.as_deref().unwrap_or("")
        };
        if execute(
            operation,
            models,
            &original,
            &segment,
            &episode,
            &mut vectors,
            true,
            Some(fallback),
        ) {
            separated_count += 1;
        }
    }
    passage_timing::after_separation(operation, models);
}

fn valid_episode(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) mod cooperative;

fn raw_path(root: &Path, job: &Job, episode: &str, channel: u8) -> std::io::Result<PathBuf> {
    if !valid_episode(episode) || channel > 2 {
        return Err(std::io::Error::other("Invalid separated audio identity"));
    }
    Ok(media_write_directory(root, job)
        .join("separated")
        .join(format!("{episode}-{channel}.wav")))
}
pub(crate) fn asset_path(
    root: &Path,
    job: &Job,
    episode: &str,
    channel: u8,
) -> std::io::Result<PathBuf> {
    let path = raw_path(root, job, episode, channel)?;
    confined_file(
        root,
        path.strip_prefix(root)
            .map_err(std::io::Error::other)?
            .to_str()
            .ok_or_else(|| std::io::Error::other("Invalid audio path"))?,
    )
}
fn remove_assets(root: &Path, job: &Job, episode: &str) {
    for channel in 0..3 {
        if let Ok(path) = raw_path(root, job, episode, channel) {
            let parent = path.parent().expect("owned audio directory");
            if owned_directory(root, parent) {
                let _ = fs::remove_file(path.with_extension("part"));
                let _ = fs::remove_file(path);
            }
        }
    }
}
fn owned_directory(root: &Path, directory: &Path) -> bool {
    fs::symlink_metadata(directory).is_ok_and(|m| m.is_dir() && !m.is_symlink())
        && fs::canonicalize(directory).is_ok_and(|p| p.starts_with(root))
}
/// Reconcile only this feature's files after recovering the durable job state.
pub(super) fn cleanup(root: &Path, store: &SqliteJobStore) -> Result<(), StoreError> {
    for summary in store.summaries()? {
        if ![
            root.join(summary.id.as_str()).join("separated"),
            root.join("derived")
                .join(summary.id.as_str())
                .join("separated"),
        ]
        .iter()
        .any(|directory| owned_directory(root, directory))
        {
            continue;
        }
        let Some(job) = store.get(&summary.id, false)? else {
            continue;
        };
        let directory = media_write_directory(root, &job).join("separated");
        if !owned_directory(root, &directory) {
            continue;
        }
        let entries = fs::read_dir(&directory).map_err(|e| StoreError::message(e.to_string()))?;
        for entry in entries {
            let entry = entry.map_err(|e| StoreError::message(e.to_string()))?;
            let path = entry.path();
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some((episode, channel)) = stem.rsplit_once('-') else {
                continue;
            };
            if !valid_episode(episode) || !matches!(channel, "0" | "1" | "2") {
                continue;
            }
            let partial = path.extension().is_some_and(|ext| ext == "part");
            if (partial
                || path.extension().is_some_and(|ext| ext == "wav")
                    && !references(&job, episode, channel.as_bytes()[0] - b'0'))
                && entry.file_type().is_ok_and(|kind| kind.is_file())
            {
                fs::remove_file(path).map_err(|e| StoreError::message(e.to_string()))?;
            }
        }
    }
    Ok(())
}
fn references(job: &Job, episode: &str, channel: u8) -> bool {
    job.document.as_ref().is_some_and(|d| {
        d.segments.iter().any(|s| {
            s.separation_candidate
                .as_ref()
                .is_some_and(|c| c.id == episode && usize::from(channel) < c.voices.len())
                || s.separation
                    .as_ref()
                    .is_some_and(|v| v.episode_id == episode && v.channel == channel)
        })
    })
}

enum RecognitionAudio {
    Pair(speakerdesk_core::ipc::SeparatedAudio),
    Trio(speakerdesk_core::ipc::SeparatedAudio<3>),
}

enum ExecuteOutcome {
    Ready {
        candidate: Candidate,
        verified: Option<separation_identity::VerifiedPair>,
        recognize: Option<RecognitionAudio>,
    },
    Rejected {
        reason: separation_identity::RejectionReason,
        verified_reason: Option<separation_identity::RejectionReason>,
    },
}

fn execute(
    operation: &OperationGuard,
    models: &dyn ApplicationModels,
    original: &Job,
    segment: &Segment,
    episode: &str,
    vectors: &mut separation_identity::SoloVectors,
    automatic: bool,
    fallback_message: Option<&str>,
) -> bool {
    let source_key = domain::source_key(original, segment);
    let result: Result<ExecuteOutcome, String> = (|| {
        if operation.cancellation.is_cancelled() {
            return Err("Separation cancelled.".into());
        }
        let path =
            crate::native::passage_recording_path(&operation.shared.data_dir, original, segment)
                .map_err(|e| e.to_string())?;
        let pcm =
            audio::read_pcm16_range(path, segment.start, segment.end).map_err(|e| e.to_string())?;
        let language = segment
            .rest
            .get("language_mode")
            .and_then(Value::as_str)
            .unwrap_or(&original.language);
        let build = |voices, model: &str, speech_ranges| Candidate {
            id: episode.into(),
            source_key: source_key.clone(),
            original: Box::new(segment.clone()),
            voices,
            model: model.into(),
            speech_ranges,
        };
        let root = &operation.shared.data_dir;
        if original.extra["passage_separation"]["model"] == domain::THREE_MODEL {
            let (audio, voices, ranges) =
                models.separate_three_passage(&pcm, language, &operation.cancellation)?;
            audio.validate(pcm.len()).map_err(|e| e.to_string())?;
            let candidate = build(
                voices.into(),
                &audio.model,
                bounded_speech_ranges(ranges, pcm.len()).into(),
            );
            if let Err(reason) = separation_identity::check_usable(&candidate, &audio, &pcm) {
                return Ok(ExecuteOutcome::Rejected {
                    reason,
                    verified_reason: None,
                });
            }
            write_audio(root, original, episode, &audio, &operation.cancellation)?;
            return Ok(ExecuteOutcome::Ready {
                candidate,
                verified: None,
                recognize: Some(RecognitionAudio::Trio(audio)),
            });
        }
        let (audio, voices, ranges) =
            models.separate_passage_with_evidence(&pcm, language, &operation.cancellation)?;
        audio.validate(pcm.len()).map_err(|e| e.to_string())?;
        let candidate = build(
            voices.into(),
            &audio.model,
            bounded_speech_ranges(ranges, pcm.len()).into(),
        );
        let (verified, verified_reason) = if original.kind == JobKind::Meeting {
            match separation_identity::VerifiedPair::prepare_checked(
                operation, models, original, &candidate, &audio, &pcm,
            ) {
                Ok(pair) => (Some(pair), None),
                Err(reason) => (None, Some(reason)),
            }
        } else {
            (None, None)
        };
        if verified.is_none()
            && let Err(reason) = separation_identity::check_usable(&candidate, &audio, &pcm)
        {
            return Ok(ExecuteOutcome::Rejected {
                reason,
                verified_reason,
            });
        }
        write_audio(root, original, episode, &audio, &operation.cancellation)?;
        let recognize = verified.is_none().then_some(RecognitionAudio::Pair(audio));
        Ok(ExecuteOutcome::Ready {
            candidate,
            verified,
            recognize,
        })
    })();
    let mut store = operation.shared.store.lock().expect("jobs");
    let snapshot = match &result {
        Ok(ExecuteOutcome::Ready {
            verified: Some(_), ..
        }) => separation_identity::Snapshot::automatic(&store, models).ok(),
        _ => None,
    };
    let mut rejected_log: Option<(
        separation_identity::RejectionReason,
        Option<separation_identity::RejectionReason>,
    )> = None;
    let published = store.update_job(&original.id, |job| {
        if !operation.current(job)
            || job.extra.get("passage_separation").and_then(|v| v["id"].as_str()) != Some(episode) {
            return Err(ApiError::new(409,"Separation was cancelled or superseded."));
        }
        job.extra.remove("passage_separation");
        let current = job.document.as_ref().and_then(|d| d.segments.iter().find(|s|s.id == segment.id));
        if current.is_none_or(|row| !separation_identity::replaceable(row)
            || domain::source_key(job, row) != source_key
            || row.reading_turns != segment.reading_turns
            || row.reading_turn_provenance != segment.reading_turn_provenance
            || row.rest.get("reading_alignment") != segment.rest.get("reading_alignment")) {
            job.extra.insert("separation_error_segment_id".into(),json!(segment.id));
            job.extra.insert("separation_error".into(),json!("The passage changed during separation. Your edits are retained."));
            job.message = RETAINED.into();
            return Ok(false);
        }
        let (candidate, verified) = match &result {
            Ok(ExecuteOutcome::Ready {
                candidate,
                verified,
                ..
            }) => (candidate, verified),
            Ok(ExecuteOutcome::Rejected {
                reason,
                verified_reason,
            }) => {
                rejected_log = Some((*reason, *verified_reason));
                if automatic {
                    if let Some(message) = fallback_message {
                        job.message = message.to_owned();
                    }
                } else {
                    job.message = "Original passage kept.".into();
                }
                return Ok(false);
            }
            Err(error) => {
                tracing::warn!(%error,"saved separation failed");
                job.extra.insert("separation_error_segment_id".into(),json!(segment.id));
                job.extra.insert("separation_error".into(),json!("Separation did not finish. Original words and audio are retained. Check model setup and retry."));
                job.message = RETAINED.into();
                return Ok(false);
            }
        };
        // The tentative group exists only inside this transaction. Never expose a
        // half-written group or persist a question for the user to resolve.
        let rows=&mut job.document.as_mut().expect("current document").segments;
        let index=rows.iter().position(|s| s.id==segment.id).expect("current passage");
        let mut ready = candidate.clone();
        ready.original = Box::new(rows[index].clone());
        rows[index].separation_candidate=Some(Box::new(ready));
        let saved=match verified {
            Some(pair) => snapshot.as_ref().is_some_and(|state|pair.try_accept(job,state)),
            None => domain::accept(job,&segment.id,episode).is_ok(),
        };
        if !saved {
            job.document.as_mut().expect("current document").segments[index].separation_candidate=None;
            rejected_log = Some((separation_identity::RejectionReason::AcceptConflict, None));
            if automatic {
                if let Some(message) = fallback_message {
                    job.message = message.to_owned();
                }
            } else {
                job.message="Original passage kept.".into();
            }
            return Ok(false);
        }
        job.message="Separated voices saved.".into();
        Ok(true)
    });
    drop(store);
    if let Some((reason, verified_reason)) = rejected_log {
        if let Some(verified_reason) = verified_reason {
            tracing::info!(
                job_id = %original.id,
                segment_id = %segment.id,
                episode,
                ?reason,
                ?verified_reason,
                "separation kept original"
            );
        } else {
            tracing::info!(
                job_id = %original.id,
                segment_id = %segment.id,
                episode,
                ?reason,
                "separation kept original"
            );
        }
    }
    if let Ok(Some((current, true))) = published {
        if let Ok(ExecuteOutcome::Ready {
            candidate,
            recognize: Some(audio),
            ..
        }) = result
        {
            match audio {
                RecognitionAudio::Pair(audio) => {
                    recognize_accepted(operation, models, &current, &candidate, audio, vectors)
                }
                RecognitionAudio::Trio(audio) => {
                    recognize_accepted(operation, models, &current, &candidate, audio, vectors)
                }
            }
        }
        true
    } else {
        remove_assets(&operation.shared.data_dir, original, episode);
        false
    }
}

fn bounded_speech_ranges<const N: usize>(
    ranges: [Vec<(usize, usize)>; N],
    length: usize,
) -> [Vec<(usize, usize)>; N] {
    ranges.map(|ranges| {
        if ranges.len() <= 256
            && ranges
                .iter()
                .all(|(start, end)| start < end && *end <= length)
        {
            ranges
        } else {
            Vec::new()
        }
    })
}

fn write_audio<const N: usize>(
    root: &Path,
    original: &Job,
    episode: &str,
    audio: &speakerdesk_core::ipc::SeparatedAudio<N>,
    cancellation: &CancellationToken,
) -> Result<(), String> {
    for (channel, pcm) in audio.channels.iter().enumerate() {
        if cancellation.is_cancelled() {
            return Err("Separation cancelled.".into());
        }
        let path = raw_path(root, original, episode, channel as u8).map_err(|e| e.to_string())?;
        let directory = path.parent().expect("owned audio directory");
        fs::create_dir_all(directory).map_err(|e| e.to_string())?;
        let authority = fs::canonicalize(root).map_err(|e| e.to_string())?;
        if !fs::canonicalize(directory)
            .map_err(|e| e.to_string())?
            .starts_with(&authority)
            || fs::symlink_metadata(directory)
                .map_err(|e| e.to_string())?
                .is_symlink()
        {
            return Err("Separated audio directory is not owned by this app.".into());
        }
        let partial = path.with_extension("part");
        // New unpredictable identities never replace an existing file or follow its link.
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial)
            .map_err(|e| e.to_string())?;
        let mut writer = audio::RecordingWriter::create(&partial).map_err(|e| e.to_string())?;
        writer.write_samples(pcm).map_err(|e| e.to_string())?;
        drop(writer);
        speakerdesk_core::filesystem::sync_file(&partial).map_err(|e| e.to_string())?;
        speakerdesk_core::filesystem::rename(&partial, &path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub(super) fn interrupt(job: &mut Job) {
    if let Some(pending) = job.extra.remove("passage_separation") {
        job.extra.insert(
            "separation_error_segment_id".into(),
            pending["segment_id"].clone(),
        );
        job.message = RETAINED.into();
        job.extra.insert(
            "separation_error".into(),
            json!("Separation stopped. Original words and audio are retained."),
        );
    }
}

fn recognize_accepted<const N: usize>(
    operation: &OperationGuard,
    models: &dyn ApplicationModels,
    original: &Job,
    candidate: &Candidate,
    audio: speakerdesk_core::ipc::SeparatedAudio<N>,
    vectors: &mut separation_identity::SoloVectors,
) {
    let Ok(ranges) = candidate.speech_ranges.clone().try_into() else {
        return;
    };
    let ranges = bounded_speech_ranges::<N>(ranges, audio.channels[0].len());
    if ranges.iter().all(Vec::is_empty) {
        return;
    }
    let mut state = {
        let mut store = operation.shared.store.lock().expect("store");
        let Ok(Some(current)) = store.get(&original.id, false) else {
            return;
        };
        if !operation.current(&current) {
            return;
        }
        match super::separation_identity::Identity::begin(
            models,
            &mut store,
            &current,
            &candidate.original,
            &candidate.id,
            &audio,
            &ranges,
        ) {
            Ok(Some(state)) => state,
            Ok(None) => return,
            Err(error) => {
                tracing::warn!(%error,"could not start accepted voice recognition");
                return;
            }
        }
    };
    state.vectors = std::mem::take(vectors);
    let mut completed = false;
    loop {
        let snapshot = {
            let store = operation.shared.store.lock().expect("store");
            match (
                store.get(&original.id, false),
                super::separation_identity::Snapshot::load(&store, models, &audio.model),
            ) {
                (Ok(Some(current)), Ok(snapshot)) if operation.current(&current) => {
                    (current, snapshot)
                }
                _ => break,
            }
        };
        match state.step(
            models,
            &operation.shared.data_dir,
            &operation.cancellation,
            &snapshot.0,
            &snapshot.1,
            &audio,
        ) {
            Ok(true) => {}
            Ok(false) => {
                completed = true;
                break;
            }
            Err(error) => {
                tracing::warn!(%error,"accepted voice recognition interrupted");
                break;
            }
        }
    }
    if completed {
        *vectors = std::mem::take(&mut state.vectors);
    }
    let mut store = operation.shared.store.lock().expect("store");
    let snapshot = super::separation_identity::Snapshot::load(&store, models, &audio.model).ok();
    let _ = store.update_job(&original.id, |current| {
        if completed && operation.current(current) {
            if let Some(snapshot) = &snapshot {
                state.apply(current, snapshot);
            } else {
                state.interrupt(current);
            }
        } else {
            state.interrupt(current);
        }
        Ok::<_, ApiError>(())
    });
}

pub(super) async fn discard(
    State(app): State<AppState>,
    AxumPath((jid, episode)): AxumPath<(String, String)>,
) -> Response {
    blocking(move || {
        let result = (|| {
            let id = require_job_id(&jid)?;
            let job = app
                .store()
                .update_job(&id, |job| {
                    let row = job
                        .document
                        .as_mut()
                        .and_then(|d| {
                            d.segments.iter_mut().find(|s| {
                                s.separation_candidate
                                    .as_ref()
                                    .is_some_and(|c| c.id == episode)
                            })
                        })
                        .ok_or_else(|| {
                            ApiError::new(404, "Voice estimates are no longer available.")
                        })?;
                    row.separation_candidate = None;
                    job.message = "Original passage kept.".into();
                    Ok::<_, ApiError>(())
                })?
                .map(|(job, _)| job)
                .ok_or_else(|| ApiError::new(404, NOT_FOUND))?;
            remove_assets(app.data_dir(), &job, &episode);
            Ok(job)
        })();
        respond(result)
    })
    .await
}
pub(super) async fn restore(
    State(app): State<AppState>,
    AxumPath((jid, episode)): AxumPath<(String, String)>,
) -> Response {
    blocking(move || {
        let result = (|| {
            let id = require_job_id(&jid)?;
            app.store()
                .update_job(&id, |job| {
                    domain::restore(job, &episode)?;
                    job.message = "Original passage restored.".into();
                    Ok::<_, ApiError>(())
                })?
                .map(|(job, _)| job)
                .ok_or_else(|| ApiError::new(404, NOT_FOUND))
        })();
        respond(result)
    })
    .await
}
fn respond(result: Result<Job, ApiError>) -> Response {
    match result {
        Ok(job) => Json(stored_job_json(&job)).into_response(),
        Err(error) => from_api(error),
    }
}
pub(super) async fn history(
    State(app): State<AppState>,
    AxumPath((jid, episode)): AxumPath<(String, String)>,
) -> Response {
    blocking(move || {
        let result = (|| {
            let job = load_job(&app.store(), &require_job_id(&jid)?, false)?;
            job.extra
                .get("separation_history")
                .and_then(|h| h.get(&episode))
                .cloned()
                .ok_or_else(|| ApiError::new(404, NOT_FOUND))
        })();
        match result {
            Ok(value) => Json(value).into_response(),
            Err(error) => from_api(error),
        }
    })
    .await
}
pub(super) async fn playback(
    State(app): State<AppState>,
    AxumPath((jid, episode, channel)): AxumPath<(String, String, u8)>,
    request: Request,
) -> Response {
    let path = tokio::task::spawn_blocking(move || {
        let job = load_job(&app.store(), &require_job_id(&jid).ok()?, false).ok()?;
        if !references(&job, &episode, channel) {
            return None;
        }
        asset_path(app.data_dir(), &job, &episode, channel).ok()
    })
    .await;
    let Ok(Some(path)) = path else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match tower_http::services::ServeFile::new(path)
        .try_call(request)
        .await
    {
        Ok(response) => response.map(axum::body::Body::new),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

pub(super) async fn passage_audio(
    State(app): State<AppState>,
    AxumPath((jid, pid)): AxumPath<(String, String)>,
    request: Request,
) -> Response {
    let path = tokio::task::spawn_blocking(move || {
        let job = load_job(&app.store(), &require_job_id(&jid).ok()?, false).ok()?;
        let passage = job
            .document
            .as_ref()?
            .segments
            .iter()
            .find(|s| s.id == pid)?;
        crate::native::passage_recording_path(app.data_dir(), &job, passage).ok()
    })
    .await;
    serve_audio(path.ok().flatten(), request).await
}

pub(super) async fn original_audio(
    State(app): State<AppState>,
    AxumPath((jid, episode)): AxumPath<(String, String)>,
    request: Request,
) -> Response {
    let path = tokio::task::spawn_blocking(move || {
        let job = load_job(&app.store(), &require_job_id(&jid).ok()?, false).ok()?;
        let history: domain::History =
            serde_json::from_value(job.extra.get("separation_history")?.get(&episode)?.clone())
                .ok()?;
        crate::native::passage_recording_path(app.data_dir(), &job, &history.original).ok()
    })
    .await;
    serve_audio(path.ok().flatten(), request).await
}
async fn serve_audio(path: Option<PathBuf>, request: Request) -> Response {
    let Some(path) = path else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match tower_http::services::ServeFile::new(path)
        .try_call(request)
        .await
    {
        Ok(response) => response.map(axum::body::Body::new),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

#[cfg(test)]
mod automatic_tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };

    struct CountingModel(AtomicUsize);
    impl ApplicationModels for CountingModel {
        fn infer(&self, _: &Job, _: &CancellationToken) -> Result<Document, String> {
            unreachable!()
        }
        fn separation_available(&self) -> bool {
            true
        }
        fn separate_passage(
            &self,
            _: &[f32],
            _: &str,
            _: &CancellationToken,
        ) -> Result<
            (
                speakerdesk_core::ipc::SeparatedAudio,
                [domain::CandidateVoice; 2],
            ),
            String,
        > {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err("scripted separation failure".into())
        }
    }

    #[test]
    fn queued_work_skips_capture_and_setup_without_consuming_the_attempt() {
        for activity in [Activity::Setup, Activity::recording()] {
            let root = tempfile::tempdir().unwrap();
            let app = AppState::open(root.path()).unwrap();
            let job: Job = serde_json::from_value(json!({"id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","name":"mix","status":"ready","language":"en","duration":2.,"created":0.,"updated":0.,"operation_generation":7,"document":{"speakers":{},"segments":[{"id":"mixed","start":0.,"end":2.,"speaker":"multiple_speakers","text":"original words","audio_revision":0,"speaker_activity":{"audio_revision":0,"observed_end_sample":32000,"regions":[{"start_sample":0,"end_sample":32000,"speakers":["speaker_0","speaker_1"]}]}}]}})).unwrap();
            let folder = root.path().join(job.id.as_str());
            fs::create_dir(&folder).unwrap();
            let mut writer = audio::RecordingWriter::create(folder.join("audio.wav")).unwrap();
            writer.write_samples(&vec![0.125; 32000]).unwrap();
            drop(writer);
            app.insert_job(job.clone());
            let models = Arc::new(CountingModel(AtomicUsize::new(0)));
            app.set_models(models.clone());
            let (started, waiting) = mpsc::channel();
            let (release, blocked) = mpsc::channel();
            app.worker.enqueue(move || {
                started.send(()).unwrap();
                blocked.recv().unwrap();
            });
            waiting.recv().unwrap();
            app.queue_separation(job.id.clone(), 7);
            let lease = app.admission.lease(activity).unwrap();
            let recording = if activity == Activity::recording() {
                let mut other = job.clone();
                other.id = JobId::parse("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb").unwrap();
                Some(
                    app.begin_recording_operation(&mut app.store(), &mut other)
                        .unwrap(),
                )
            } else {
                None
            };
            release.send(()).unwrap();
            app.drain();
            let skipped = app.store().get(&job.id, false).unwrap().unwrap();
            assert_eq!(models.0.load(Ordering::SeqCst), 0);
            assert!(!skipped.extra.contains_key("separation_attempts"));
            assert_eq!(skipped.document, job.document);
            drop(recording);
            drop(lease);
            app.queue_separation(job.id.clone(), 7);
            app.drain();
            let attempted = app.store().get(&job.id, false).unwrap().unwrap();
            assert_eq!(models.0.load(Ordering::SeqCst), 1);
            assert!(attempted.extra.contains_key("separation_attempts"));
            assert_eq!(attempted.document, job.document);
        }
    }
}
