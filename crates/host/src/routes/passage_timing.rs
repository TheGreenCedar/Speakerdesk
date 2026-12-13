//! Time exact saved words against the retained input or isolated channel.
use super::*;
use speakerdesk_core::{alignment, live::segment_version};

fn edited(row: &Segment) -> bool {
    row.protected_fields
        .as_ref()
        .is_some_and(|fields| !fields.is_empty())
}

fn needs_timing(row: &Segment) -> bool {
    (edited(row) || row.separation.is_some())
        && row.rest.get("deleted") != Some(&Value::Bool(true))
        && !row.rest.contains_key("reading_alignment")
        && !row.text.trim().is_empty()
        && row.end - row.start <= alignment::MAX_SAMPLES as f64 / 16000.
}

pub(super) fn enqueue(app: &AppState, job: &Job) {
    if job.status != "ready"
        || !job.document.as_ref().is_some_and(|doc| {
            doc.segments
                .iter()
                .any(|row| edited(row) && needs_timing(row))
        })
    {
        return;
    }
    let id = job.id.clone();
    let queue = app.worker.queue_handle();
    let admission = app.admission.clone();
    let shared = Arc::downgrade(&app.shared);
    tokio::spawn(async move {
        while let Some(window) = admission.timing_window().await {
            let Some(shared) = shared.upgrade() else {
                return;
            };
            let cancel = window.clone();
            let leases = admission.clone();
            let id = id.clone();
            let (done, finished) = tokio::sync::oneshot::channel::<()>();
            queue.enqueue(move || {
                let _done = done;
                // Setup may have been cancelled while the edit waited. Don't
                // claim the child or block updates when there is no work to run.
                let models = shared.models.lock().expect("models").clone();
                if cancel.is_cancelled() || models.live_alignment().is_none() {
                    return;
                }
                let Ok(_lease) = leases.lease(Activity::Timing) else {
                    return;
                };
                if cancel.is_cancelled() {
                    return;
                }
                let Ok(Some(mut job)) = shared.store.lock().expect("jobs").get(&id, false) else {
                    return;
                };
                run(&shared, &mut job, models.as_ref(), &cancel);
            });
            // A cancelled window resumes from the latest saved document after capture.
            let _ = finished.await;
            if !window.is_cancelled() {
                return;
            }
        }
    });
}

/// Separate first so unfinished identity checks never change the retained
/// crop. Read back the actual saved PCM once and publish the times together.
pub(super) fn after_separation(operation: &OperationGuard, models: &dyn ApplicationModels) {
    let shared = &operation.shared;
    let Ok(Some(mut job)) = shared.store.lock().expect("jobs").get(&operation.id, false) else {
        return;
    };
    if operation.current(&job) {
        run(shared, &mut job, models, &operation.cancellation);
    }
}

pub(super) fn run(
    shared: &Shared,
    job: &mut Job,
    models: &dyn ApplicationModels,
    cancel: &CancellationToken,
) {
    let Some(doc) = job.document.as_ref().filter(|_| job.status == "ready") else {
        return;
    };
    let Some(vocabulary) = models.live_alignment() else {
        return;
    };
    let Some(child) = models.live_models(cancel) else {
        return;
    };
    let mut results = HashMap::new();
    for row in doc.segments.iter().filter(|s| needs_timing(s)) {
        if cancel.is_cancelled() {
            return;
        }
        // A later switch changes the meeting default, never a prior passage.
        let language = row
            .language
            .as_deref()
            .or_else(|| row.rest.get("language_mode").and_then(Value::as_str))
            .unwrap_or(&job.language);
        if !languages::is_supported(language) && !(edited(row) && language == languages::AUTOMATIC)
        {
            continue;
        }
        let Ok(path) = crate::native::passage_recording_path(&shared.data_dir, job, row) else {
            continue;
        };
        let Ok(pcm) = retry::passage_pcm(&path, row) else {
            continue;
        };
        let start = (row.start * 16000.).round() as i64;
        if let Ok(mut evidence) = vocabulary.align(&child, &pcm, &row.text, start, language) {
            if edited(row) {
                evidence["text_source"] = json!("editor");
            }
            results.insert(&row.id, (row, evidence));
        }
    }
    if results.is_empty() || cancel.is_cancelled() {
        return;
    }

    // The owner lock covers reload and write only. Keep the editor revision:
    // these derived timestamps do not constitute another user edit.
    let mut store = shared.store.lock().expect("jobs");
    let Ok(Some(mut current)) = store.get(&job.id, false) else {
        return;
    };
    if current.status != "ready"
        || current.extra.get("deletion_pending") == Some(&Value::Bool(true))
        || current.extra.get("operation_generation") != job.extra.get("operation_generation")
        || current.language != job.language
        || cancel.is_cancelled()
    {
        return;
    }
    let Some(mut document) = current.document.take() else {
        return;
    };
    let mut changed = false;
    for row in &mut document.segments {
        let Some((old, evidence)) = results.remove(&row.id) else {
            continue;
        };
        if needs_timing(row)
            && segment_version(old) == segment_version(row)
            && crate::native::passage_audio_unchanged(&current, job, row, old)
        {
            alignment::attach(row, evidence);
            changed |= row.rest.contains_key("reading_alignment");
        }
    }
    current.document = Some(document);
    if changed {
        match store.put(&current, None) {
            Ok(()) => *job = current,
            Err(error) => tracing::warn!(%error, "could not save corrected word times"),
        }
    }
}
