//! Retry just the missing speaker observations of a completed import.
use super::*;

pub(super) async fn retry(
    State(app): State<AppState>,
    AxumPath(jid): AxumPath<String>,
    body: Bytes,
) -> Response {
    blocking(move || match start(&app, &jid, &body) {
        Ok(job) => (StatusCode::ACCEPTED, Json(job)).into_response(),
        Err(error) => from_api(error),
    })
    .await
}

fn start(app: &AppState, jid: &str, body: &[u8]) -> Result<Value, ApiError> {
    let id = require_job_id(jid)?;
    let revision = json_body(body)?["revision"].as_i64();
    let lease = app
        .admission
        .lease(Activity::Refinement)
        .map_err(|e| ApiError::new(409, e.message()))?;
    let mut store = app.store();
    let mut job = load_job(&store, &id, false)?;
    if revision != Some(job.revision)
        || job.status != "ready"
        || job.kind != JobKind::Import
        || job.extra.get("import_resumable") == Some(&Value::Bool(true))
        || !job
            .document
            .as_ref()
            .and_then(|doc| doc.provenance.as_ref())
            .is_some_and(|p| p["speaker_analysis"] == "failed")
    {
        return Err(ApiError::new(
            409,
            "Speaker analysis is unavailable for this version of the recording.",
        ));
    }
    let path = crate::native::recording_path(app.data_dir(), &job)
        .map_err(|_| ApiError::new(409, messages::RETRY_NEEDS_AUDIO))?;
    let operation = app.begin_refinement_operation(&mut store, &mut job)?;
    drop(store);
    let response = detail_json(&job, false, None, true);
    let models = app.models();
    app.worker.enqueue(move || {
        let _lease = lease;
        let prepared = (|| {
            let worker = models.live_models(&operation.cancellation)?;
            let reader = audio::RecordingReader::open(path).ok()?;
            let mut document = job.document.take()?;
            speakerdesk_core::import::retry_speakers(&worker, &reader, &mut document).ok()?;
            imports::checked_document(document, job.duration?).ok()
        })();
        let update = operation
            .shared
            .store
            .lock()
            .expect("store")
            .update_job(&id, |current| {
                if !operation.current(current)
                    || current.revision != job.revision
                    || current.status != "ready"
                {
                    return Err(ApiError::new(409, messages::RETRY_STALE));
                }
                let success = prepared.is_some();
                if let Some(document) = prepared {
                    current.document = Some(document);
                    current.message = "Speaker analysis finished. Your words are unchanged.".into();
                } else {
                    current.message =
                        "Couldn’t identify the speakers. Your words are unchanged.".into();
                }
                Ok::<_, ApiError>(success)
            });
        if matches!(update, Ok(Some((_, true)))) {
            operation.check_saved_voices(models.as_ref());
        }
    });
    Ok(response)
}
