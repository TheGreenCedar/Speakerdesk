use super::worker::{RecoveryPlan, Worker, worker};
use super::{Action, Control, Progress, conflict, number, update};
use crate::{
    admission::ActivityLease,
    capture::{CaptureConfig, CapturePhase, CaptureSnapshot, CaptureSupervisor, Command},
    routes::{AppState, OperationGuard, stored_job_json},
};
use serde_json::{Value, json};
use speakerdesk_core::{
    error::{ApiError, ChildError, StoreError},
    ids::JobId,
    live::{AudioNotice, LiveCommand, LiveError},
    store::JobStore,
};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::{mpsc, watch};

struct Recording {
    app: AppState,
    id: JobId,
    operation: Arc<OperationGuard>,
    language: String,
    epoch: i64,
    received: i64,
    worker: Option<Worker>,
    progress: watch::Sender<Progress>,
    failure: Option<String>,
    phase: CapturePhase,
    pause_pending: bool,
    pause_sequence: u64,
    stopping: bool,
    recovery_attempted: bool,
    cleanup_error: Option<String>,
    repaired_from: Option<u32>,
    rolling: crate::routes::refinement::Rolling,
}

fn invalidate_repaired_audio(job: &mut speakerdesk_core::document::Job, from: u32) {
    for key in [
        "live_stream_generation",
        "language_context_generation",
        "audio_revision",
    ] {
        let next = job
            .extra
            .get(key)
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .saturating_add(1);
        job.extra.insert(key.into(), json!(next));
    }
    job.extra
        .insert("capture_repaired_from_sample".into(), json!(from));
    if let Some(document) = &mut job.document {
        document.diarization.retain(|turn| {
            turn["end"]
                .as_f64()
                .is_some_and(|end| end * 16000. <= f64::from(from))
        });
        for row in &mut document.segments {
            if row.end * 16000. <= f64::from(from) {
                continue;
            }
            // Keep human words and geometry. Acoustic claims referred to the old
            // samples and cannot remain authoritative after source repair.
            row.audio_revision = Some(row.audio_revision.unwrap_or(0).saturating_add(1));
            row.machine_revision = Some(row.machine_revision.unwrap_or(0).saturating_add(1));
            row.language_detection = None;
            row.acoustic_evidence = None;
            row.speaker_activity = None;
            row.alignment = None;
            row.reading_turns = None;
            row.reading_turn_provenance = None;
            row.retry_candidate = None;
            row.separation_candidate = None;
            row.review = Some(true);
            row.review_resolution = None;
            for key in [
                "text_audio_anchor",
                "reading_alignment",
                "initial_speaker_activity",
                "voice_eligible",
                "audio_state",
            ] {
                row.rest.remove(key);
            }
            row.rest.insert("canonical_state".into(), json!("sealed"));
            row.rest.insert(
                "canonical_unresolved".into(),
                json!("capture_audio_repaired"),
            );
            row.rest.insert("finalized".into(), json!(true));
            if row.protected_fields.as_ref().is_none_or(Vec::is_empty) {
                row.refinement_state = Some("unresolved".into());
            }
        }
    }
}
impl Recording {
    async fn mutate(
        &self,
        change: impl FnOnce(&mut speakerdesk_core::document::Job) -> Result<(), ApiError>
        + Send
        + 'static,
    ) -> Result<Value, ApiError> {
        let app = self.app.clone();
        let id = self.id.clone();
        let op = self.operation.clone();
        tokio::task::spawn_blocking(move || {
            update(&app, &id, &op, change).map(|j| stored_job_json(&j))
        })
        .await
        .map_err(|e| ApiError::new(500, e.to_string()))?
    }
    fn feed(&mut self, end: u32) -> Result<(), LiveError> {
        if let Some(worker) = &self.worker {
            if worker.result.borrow().is_some() {
                return Err(worker
                    .failed()
                    .unwrap_or_else(|| "Live worker ended before capture".into()));
            }
            while self.received < i64::from(end) {
                let next = (self.received + 16000).min(i64::from(end));
                worker.push(LiveCommand::Audio(AudioNotice {
                    start_sample: self.received,
                    end_sample: next,
                    language_epoch: self.epoch,
                    language: self.language.clone(),
                }))?;
                self.received = next;
            }
        }
        Ok(())
    }
    async fn fail(&mut self, message: String) {
        if self.failure.is_none() {
            self.failure = Some(message.clone());
            self.progress
                .send_modify(|p| p.error = Some(message.clone()));
            self.progress.send_modify(|p| p.recovering = false);
            let _ = self.mutate(move |job| {
                job.message=format!("Live transcription stopped: {message}. Audio is still being recorded. Stop to retain the recording.");
                job.extra.insert("live_inference_error".into(),json!(message));
                if let Some(recovery)=job.extra.get_mut("live_recovery") {
                    recovery["status"]=json!("failed");
                }
                if let Some(pause)=job.extra.get_mut("pause_flush") && pause["status"]=="pending" {
                    pause["status"]=json!("unavailable");
                }
                Ok(())
            }).await;
        }
    }
    async fn recover(
        &mut self,
        error: LiveError,
        snapshot: &CaptureSnapshot,
        dual: bool,
    ) -> Result<(), ApiError> {
        if self.recovery_attempted
            || !matches!(
                error,
                LiveError::Child(ChildError::ProcessLost { .. } | ChildError::Timeout)
            )
            || self.operation.cancellation.is_cancelled()
        {
            self.fail(error.to_string()).await;
            return Ok(());
        }
        self.recovery_attempted = true;
        let rolling = self.rolling.clone();
        let app = self.app.clone();
        let op = self.operation.clone();
        tokio::task::spawn_blocking(move || rolling.interrupt(&app, &op))
            .await
            .map_err(|e| ApiError::new(500, e.to_string()))??;
        if let Some(worker) = self.worker.take()
            && let Err(error) = worker.join().await
        {
            self.cleanup_error = Some(error.to_string());
            self.fail(error.to_string()).await;
            return Ok(());
        }
        let app = self.app.clone();
        let id = self.id.clone();
        let op = self.operation.clone();
        let through = i64::from(snapshot.committed_sample);
        let plan = tokio::task::spawn_blocking(move || {
            app.store()
                .update_job(&id, |job| {
                    if !op.current(job) {
                        return Err(conflict("Recording was cancelled before recovery."));
                    }
                    RecoveryPlan::prepare(job, through)
                })?
                .map(|(_, plan)| plan)
                .ok_or_else(|| conflict("Recording disappeared before recovery."))
        })
        .await
        .map_err(|e| ApiError::new(500, e.to_string()))?;
        let plan = match plan {
            Ok(plan) => plan,
            Err(error) => {
                self.fail(error.message).await;
                return Ok(());
            }
        };
        self.received = through;
        self.progress.send_modify(|p| {
            p.recovering = true;
            p.error = None;
        });
        match worker(
            self.app.clone(),
            self.id.clone(),
            self.language.clone(),
            dual,
            snapshot.clone(),
            self.operation.clone(),
            self.progress.clone(),
            Some(plan),
            self.rolling.clone(),
        )
        .await
        {
            Ok(worker) => self.worker = Some(worker),
            Err(error) => self.fail(error.to_string()).await,
        }
        Ok(())
    }
    async fn snapshot(&mut self, snapshot: &CaptureSnapshot, dual: bool) -> Result<(), ApiError> {
        self.progress
            .send_modify(|p| p.levels = snapshot.levels.clone());
        if let Some(from) = snapshot.repaired_from_sample
            && self.repaired_from.is_none_or(|prior| from < prior)
        {
            self.repaired_from = Some(from);
            // Invalidate durable publication before signalling any model owner.
            self.mutate(move |job| {
                invalidate_repaired_audio(job, from);
                Ok(())
            })
            .await?;
            let app = self.app.clone();
            let op = self.operation.clone();
            let rolling = self.rolling.clone();
            tokio::task::spawn_blocking(move || rolling.interrupt(&app, &op))
                .await
                .map_err(|e| ApiError::new(500, e.to_string()))??;
            if let Some(worker) = self.worker.take() {
                worker.cancel();
                if let Err(error) = worker.join().await {
                    self.cleanup_error = Some(error.to_string());
                }
            }
            self.fail("Delayed capture audio was retained. Affected passages need review against the repaired recording".into()).await;
        }
        let app = self.app.clone();
        let id = self.id.clone();
        let duration = f64::from(snapshot.committed_sample) / 16000.;
        tokio::task::spawn_blocking(move || app.store().checkpoint_duration(&id, duration))
            .await
            .map_err(|e| ApiError::new(500, e.to_string()))??;
        if self.worker.is_none()
            && self.failure.is_none()
            && (!dual || snapshot.source_catalog.is_some())
        {
            let catalog = snapshot.source_catalog.clone();
            let receipt = snapshot.processing.clone();
            if catalog.is_some() {
                self.mutate(move |job| {
                    if let Some(receipt) = receipt {
                        job.extra.insert(
                            "capture_processing".into(),
                            json!({"basename":"capture-processing.json","sha256":receipt.sha256}),
                        );
                    }
                    if let Some(catalog) = catalog {
                        job.extra.insert("capture_source_catalog".into(), catalog);
                    }
                    Ok(())
                })
                .await?;
            }
            match worker(
                self.app.clone(),
                self.id.clone(),
                self.language.clone(),
                dual,
                snapshot.clone(),
                self.operation.clone(),
                self.progress.clone(),
                None,
                self.rolling.clone(),
            )
            .await
            {
                Ok(worker) => self.worker = Some(worker),
                Err(e) => self.fail(e.to_string()).await,
            }
        }
        if self.failure.is_none()
            && let Err(e) = self.feed(snapshot.committed_sample)
        {
            self.recover(e, snapshot, dual).await?;
        }
        if self.phase != snapshot.phase
            && !(self.phase == CapturePhase::Resuming && snapshot.phase == CapturePhase::Paused)
        {
            self.phase = snapshot.phase;
            let phase = snapshot.phase;
            if !self.stopping
                && matches!(
                    phase,
                    CapturePhase::Recording | CapturePhase::Paused | CapturePhase::Stopping
                )
            {
                self.mutate(move |job| {
                    job.status = match phase {
                        CapturePhase::Recording => "recording",
                        CapturePhase::Paused => "paused",
                        _ => "finishing",
                    }
                    .into();
                    if !job.extra.contains_key("live_inference_error") {
                        job.message = match phase {
                            CapturePhase::Recording => "Recording…",
                            CapturePhase::Paused => "Paused",
                            _ => "Finishing saved audio…",
                        }
                        .into();
                    }
                    Ok(())
                })
                .await?;
            }
            if phase == CapturePhase::Paused && self.pause_pending {
                self.pause_pending = false;
                if self.failure.is_some() {
                    self.mutate(|job| {
                        job.extra
                            .insert("pause_flush".into(), json!({"status":"unavailable"}));
                        Ok(())
                    })
                    .await?;
                } else if let Some(worker) = &self.worker {
                    let through = self.received;
                    self.mutate(move |job| {
                        job.extra["pause_flush"]["through_sample"] = json!(through);
                        Ok(())
                    })
                    .await?;
                    worker
                        .push(LiveCommand::Flush {
                            request_id: Some(format!("pause-{}", self.pause_sequence)),
                            through_sample: Some(self.received),
                        })
                        .map_err(|e| conflict(e.to_string()))?;
                }
            }
        }
        Ok(())
    }
    async fn accuracy(&self, resume: bool) -> Result<Value, ApiError> {
        if resume && (self.stopping || self.failure.is_some() || self.progress.borrow().recovering)
        {
            return Err(conflict(
                "Wait for live transcription to finish before resuming accuracy.",
            ));
        }
        let app = self.app.clone();
        let op = self.operation.clone();
        let rolling = self.rolling.clone();
        let job = tokio::task::spawn_blocking(move || rolling.action(&app, &op, resume))
            .await
            .map_err(|e| ApiError::new(500, e.to_string()))??;
        if let Some(worker) = &self.worker {
            worker.wake();
        }
        Ok(stored_job_json(&job))
    }
    async fn control(
        &mut self,
        action: Action,
        capture: &crate::capture::CaptureSession,
    ) -> Result<Value, ApiError> {
        if let Action::Accuracy { resume } = &action {
            return self.accuracy(*resume).await;
        }
        if self.stopping {
            return Err(conflict("This meeting is finishing."));
        }
        match action {
            Action::Accuracy { .. } => unreachable!("handled before capture controls"),
            Action::Stop => {
                let app = self.app.clone();
                let op = self.operation.clone();
                let rolling = self.rolling.clone();
                let interrupted = tokio::task::spawn_blocking(move || rolling.interrupt(&app, &op))
                    .await
                    .map_err(|e| ApiError::new(500, e.to_string()));
                capture
                    .command(Command::Stop)
                    .map_err(|e| conflict(e.to_string()))?;
                self.stopping = true;
                interrupted??;
                self.mutate(|job| {
                    job.status = "finishing".into();
                    job.message = "Finishing saved audio…".into();
                    Ok(())
                })
                .await
            }
            Action::Pause => {
                if self.phase != CapturePhase::Recording || self.pause_pending {
                    return Err(conflict("This meeting is not recording."));
                }
                capture
                    .command(Command::Pause)
                    .map_err(|e| conflict(e.to_string()))?;
                self.pause_pending = true;
                self.pause_sequence += 1;
                let request_id = format!("pause-{}", self.pause_sequence);
                self.mutate(move |job| {
                    job.extra.insert(
                        "pause_flush".into(),
                        json!({"request_id":request_id,"status":"pending"}),
                    );
                    Ok(())
                })
                .await
            }
            Action::Resume => {
                if self.phase != CapturePhase::Paused {
                    return Err(conflict("This meeting is not paused."));
                }
                let job = self
                    .mutate(|job| {
                        if job
                            .extra
                            .get("pause_flush")
                            .and_then(|p| p.get("status"))
                            .and_then(Value::as_str)
                            == Some("pending")
                        {
                            return Err(conflict("Wait for paused audio to finish processing."));
                        }
                        job.message = "Resuming recording…".into();
                        Ok(())
                    })
                    .await?;
                capture
                    .command(Command::Resume)
                    .map_err(|e| conflict(e.to_string()))?;
                // The actor owns this transition before the next HTTP command;
                // a second Resume must not queue another qualification attempt.
                self.phase = CapturePhase::Resuming;
                Ok(job)
            }
            Action::Language { language, revision } => {
                if self.failure.is_some()
                    || self.progress.borrow().recovering
                    || self.worker.is_none()
                    || !matches!(self.phase, CapturePhase::Recording | CapturePhase::Paused)
                {
                    return Err(conflict(
                        "Live language changes require a running transcription worker.",
                    ));
                }
                let sample = self.received;
                let next = self.epoch + 1;
                let chosen = language.clone();
                let value=self.mutate(move|job|{
                    if number(job,"language_revision")!=revision{return Err(conflict("The meeting language changed. Reload and try again."));}
                    if number(job,"language_acknowledged_revision")!=revision{return Err(conflict("Wait for the previous language boundary to be processed."));}
                    job.language=chosen.clone();job.extra.insert("language_revision".into(),json!(next));job.extra.insert("language_epoch".into(),json!(next));
                    let history=job.extra.get_mut("language_history").and_then(Value::as_array_mut).ok_or_else(||conflict("Meeting language history is missing."))?;
                    history.push(json!({"epoch":next,"generation":next,"language":chosen,"start_sample":sample}));
                    let history=history.clone();
                    if let Some(provenance)=job.document.as_mut().and_then(|d|d.provenance.as_mut()).and_then(Value::as_object_mut){provenance.insert("language_history".into(),json!(history));}
                    Ok(())
                }).await?;
                self.worker
                    .as_ref()
                    .expect("checked worker")
                    .push(LiveCommand::Language {
                        language: language.clone(),
                        generation: next,
                        start_sample: sample,
                    })
                    .map_err(|e| conflict(e.to_string()))?;
                self.language = language;
                self.epoch = next;
                let app = self.app.clone();
                let chosen = self.language.clone();
                tokio::task::spawn_blocking(move || {
                    app.store().set_preference("default_language", &chosen)
                })
                .await
                .map_err(|e| ApiError::new(500, e.to_string()))??;
                let mut value = value;
                value
                    .as_object_mut()
                    .expect("stored job")
                    .insert("default_language".into(), json!(self.language));
                Ok(value)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn record(
    app: AppState,
    id: JobId,
    language: String,
    sources: Vec<String>,
    helper: PathBuf,
    operation: Arc<OperationGuard>,
    _lease: ActivityLease,
    mut controls: mpsc::Receiver<Control>,
    progress: watch::Sender<Progress>,
) -> Result<(), StoreError> {
    let dual = sources.len() == 2;
    let mut state = Recording {
        app: app.clone(),
        id: id.clone(),
        operation: operation.clone(),
        language,
        epoch: 0,
        received: 0,
        worker: None,
        progress,
        failure: None,
        phase: CapturePhase::Starting,
        pause_pending: false,
        pause_sequence: 0,
        stopping: false,
        recovery_attempted: false,
        cleanup_error: None,
        repaired_from: None,
        rolling: crate::routes::refinement::Rolling::new(),
    };
    let config = CaptureConfig {
        job_id: id.as_str().into(),
        folder: app.data_dir().join(id.as_str()),
        microphone: sources.iter().any(|s| s == "microphone"),
        system: sources.iter().any(|s| s == "system"),
        echo_library: app
            .meeting_manager()
            .lock()
            .expect("meeting")
            .echo_library
            .clone(),
    };
    let capture = CaptureSupervisor::spawn(helper, config).await;
    let mut cleanup = Ok(());
    let mut retained_snapshot = None;
    let result = match capture {
        Err(error) => Err(error.to_string()),
        Ok(capture) => {
            let mut updates = capture.updates.clone();
            let running=async{
                loop {
                    let snapshot=updates.borrow_and_update().clone();
                    state.snapshot(&snapshot,dual).await.map_err(|e|e.message)?;
                    if matches!(snapshot.phase,CapturePhase::Stopped|CapturePhase::Failed){break Ok::<_,String>(());}
                    tokio::select!{
                        _=operation.cancellation.cancelled()=>break Err("Recording interrupted. Captured audio and edits are retained.".into()),
                        changed=updates.changed()=>{if changed.is_err(){break Err("Capture notices closed unexpectedly".into());}},
                        request=controls.recv()=>{
                            let Some(request)=request else{break Err("Meeting controls closed".into());};
                            // Observe every committed endpoint before freezing a language boundary.
                            let snapshot=updates.borrow_and_update().clone();
                            state.snapshot(&snapshot,dual).await.map_err(|e|e.message)?;
                            let response=state.control(request.action,&capture).await;
                            let _=request.reply.send(response);
                        }
                        _=async{match &mut state.worker {Some(w)=>{let _=w.result.changed().await;},None=>std::future::pending::<()>().await}}, if state.failure.is_none()=>{
                            if let Some(error)=state.worker.as_ref().and_then(Worker::failed){let snapshot=updates.borrow().clone();state.recover(error,&snapshot,dual).await.map_err(|e|e.message)?;}
                            else if state.worker.as_ref().is_some_and(|w|w.result.has_changed().is_err()){state.fail("Live worker ended unexpectedly".into()).await;}
                        }
                    }
                }
            }.await;
            // A capture failure is a product failure; a failed join is a cleanup failure.
            match capture.finish().await {
                Ok(final_snapshot) => {
                    retained_snapshot = Some(final_snapshot.clone());
                    if !operation.cancellation.is_cancelled() {
                        if let Err(e) = state.snapshot(&final_snapshot, dual).await {
                            state.failure.get_or_insert(e.message);
                        }
                    } else {
                        let app = app.clone();
                        let id = id.clone();
                        let duration = f64::from(final_snapshot.committed_sample) / 16000.;
                        let _ = tokio::task::spawn_blocking(move || {
                            app.store().checkpoint_duration(&id, duration)
                        })
                        .await;
                    }
                    let app = app.clone();
                    let id = id.clone();
                    let raw = final_snapshot.raw_sample;
                    let source_end_samples = final_snapshot.source_end_samples.clone();
                    let clean = final_snapshot.committed_sample;
                    let late = final_snapshot.late_samples;
                    let rebuilt = final_snapshot.derived_rebuilt;
                    let repaired_from = final_snapshot.repaired_from_sample;
                    let healthy = running.is_ok()
                        && final_snapshot.phase == CapturePhase::Stopped
                        && final_snapshot.error.is_none()
                        && state.failure.is_none()
                        && clean > 0;
                    let operation = operation.clone();
                    let coverage=tokio::task::spawn_blocking(move||app.store().update_job(&id,|job| {
                        job.extra.insert("capture_audio_coverage".into(),json!({"raw_samples":raw,"source_end_samples":source_end_samples,"clean_samples":clean,"sample_rate":16000,"late_samples":late,"derived_rebuilt":rebuilt,"repaired_from_sample":repaired_from}));
                        if healthy && operation.current(job) {
                            job.message = "Audio saved. Finishing transcript…".into();
                        }
                        Ok::<_,StoreError>(())
                    })).await;
                    if let Err(error) = coverage
                        .map_err(|e| StoreError::message(e.to_string()))
                        .and_then(|r| r)
                    {
                        cleanup = Err(error);
                    }
                    running.and_then(|()| final_snapshot.error.map_or(Ok(()), Err))
                }
                Err(error) => {
                    let message = format!("Capture cleanup failed: {error}");
                    let saved = message.clone();
                    let _ = state
                        .mutate(move |job| {
                            job.status = "failed".into();
                            job.message = saved;
                            let generation =
                                job.extra["operation_generation"].as_u64().unwrap_or(0);
                            job.extra
                                .insert("operation_generation".into(), json!(generation + 1));
                            Ok(())
                        })
                        .await;
                    operation.cancellation.cancel();
                    cleanup = Err(StoreError::message(message.clone()));
                    Err(message)
                }
            }
        }
    };
    if state.worker.is_none() && result.is_ok() && state.failure.is_none() {
        state.failure = Some("Capture ended before live inference could initialize".into());
    }
    {
        let app = app.clone();
        let operation = operation.clone();
        let rolling = state.rolling.clone();
        match tokio::task::spawn_blocking(move || rolling.interrupt(&app, &operation)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                cleanup = Err(StoreError::message(e.message));
            }
            Err(e) => {
                cleanup = Err(StoreError::message(e.to_string()));
            }
        }
    }
    state.stopping = true;
    while let Some(worker) = state.worker.take() {
        if worker.result.borrow().is_none() {
            let command = if operation.cancellation.is_cancelled() {
                LiveCommand::Shutdown
            } else {
                LiveCommand::Stop
            };
            if let Err(e) = worker.push(command) {
                state.failure.get_or_insert(e.to_string());
            }
        }
        let joining = worker.join();
        tokio::pin!(joining);
        let joined = loop {
            tokio::select! {
                result = &mut joining => break result,
                request = controls.recv(), if !controls.is_closed() => {
                    if let Some(request) = request {
                        let response = match request.action {
                            Action::Accuracy { resume } => state.accuracy(resume).await,
                            _ => Err(conflict("This meeting is finishing.")),
                        };
                        let _ = request.reply.send(response);
                    }
                }
            }
        };
        match joined {
            Ok(Err(error)) => {
                if state.failure.is_none()
                    && let Some(snapshot) = &retained_snapshot
                {
                    // EOF may be the first operation to observe a dead child. The capture
                    // writer is already drained; reconstruct its final saved prefix once.
                    if let Err(e) = state.recover(error, snapshot, dual).await {
                        state.failure.get_or_insert(e.message);
                    }
                } else {
                    state.failure.get_or_insert(error.to_string());
                }
            }
            Err(e) => cleanup = Err(e),
            Ok(Ok(())) => {}
        }
    }
    controls.close();
    while let Ok(request) = controls.try_recv() {
        let _ = request
            .reply
            .send(Err(conflict("This meeting has finished.")));
    }
    if let Err(e) = result {
        state.failure.get_or_insert(e);
    }
    if cleanup.is_err() {
        state
            .failure
            .get_or_insert("Live worker cleanup could not be confirmed".into());
    }
    if let Some(error) = state.cleanup_error.take() {
        cleanup = Err(StoreError::message(error));
    }
    if !operation.cancellation.is_cancelled() {
        let failure = state.failure.clone();
        if let Err(e)=state.mutate(move|job|{job.status=if failure.is_some(){"failed"}else{"ready"}.into();job.message=failure.map_or_else(||"Recording saved. Phrase text is editable; available supplied-text timing marks supported sealed passages. Sealed-passage accuracy work and your saved corrections are retained.".into(),|e|format!("{e}. Saved audio and edits are retained."));Ok(())}).await {cleanup=Err(StoreError::message(e.message));}
    }
    if cleanup.is_ok() && state.failure.is_none() && !operation.cancellation.is_cancelled() {
        // Ready is already published. This optional work keeps the existing lease/operation,
        // is cancellable, and never holds up editable text or runs on the async executor.
        let models = app.models();
        let operation = operation.clone();
        if let Err(error) =
            tokio::task::spawn_blocking(move || operation.check_saved_voices(models.as_ref())).await
        {
            cleanup = Err(StoreError::message(format!(
                "Saved voice checks did not finish: {error}"
            )));
        }
    }
    let separate =
        cleanup.is_ok() && state.failure.is_none() && !operation.cancellation.is_cancelled();
    state
        .progress
        .send_modify(|p| p.error = state.failure.take());
    let generation = operation.generation();
    drop(state);
    drop(operation);
    drop(_lease);
    if separate {
        app.queue_separation(id, generation);
    }
    cleanup
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repaired_audio_invalidates_evidence_without_erasing_words_or_user_geometry() {
        let mut job = super::super::meeting_job(
            JobId::parse("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee").unwrap(),
            "repair",
            "auto",
            &["microphone".into()],
        );
        job.document.as_mut().unwrap().segments = serde_json::from_value(json!([
            {"id":"safe","start":0.,"end":1.,"speaker":"speaker_0","text":"Earlier words","audio_revision":1,"language_detection":{"language":"en"}},
            {"id":"edited","start":1.25,"end":3.,"speaker":"speaker_2","text":"Human correction","protected_fields":["text","start","speaker"],"audio_revision":2,"machine_revision":4,"language_detection":{"language":"en"},"acoustic_evidence":{"complete":true},"canonical_state":"open"}
        ])).unwrap();
        let document = job.document.as_mut().unwrap();
        document.diarization = vec![
            json!({"start":0., "end":1., "speaker":"speaker_0"}),
            json!({"start":0.95, "end":2., "speaker":"speaker_9"}),
        ];
        document.segments[1].rest.insert(
            "initial_speaker_activity".into(),
            json!({"audio_revision":2}),
        );
        let before = document.segments.clone();
        invalidate_repaired_audio(&mut job, 16000);
        let rows = &job.document.as_ref().unwrap().segments;
        assert_eq!(
            serde_json::to_value(&rows[0]).unwrap(),
            serde_json::to_value(&before[0]).unwrap()
        );
        assert_eq!(
            (
                &rows[1].text,
                rows[1].start,
                &rows[1].speaker,
                &rows[1].protected_fields
            ),
            (
                &before[1].text,
                before[1].start,
                &before[1].speaker,
                &before[1].protected_fields
            )
        );
        assert!(rows[1].language_detection.is_none() && rows[1].acoustic_evidence.is_none());
        assert_eq!(job.document.as_ref().unwrap().diarization.len(), 1);
        assert!(!rows[1].rest.contains_key("initial_speaker_activity"));
        assert_eq!(rows[1].audio_revision, Some(3));
        assert_eq!(rows[1].machine_revision, Some(5));
        assert_eq!(rows[1].rest["canonical_state"], "sealed");
        assert_eq!(job.extra["live_stream_generation"], 1);
    }
}
