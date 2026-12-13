//! One bounded window of a continuous dictation session. Audio never becomes a job or a media file.
use super::*;

#[derive(Deserialize)]
pub(super) struct Options {
    language: String,
}

const MAX_BYTES: usize = 24 * limits::SAMPLE_RATE as usize * 2;

pub(super) async fn transcribe(
    State(app): State<AppState>,
    Query(options): Query<Options>,
    request: Request,
) -> Response {
    if options.language != languages::AUTOMATIC && !languages::is_supported(&options.language) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "Choose a supported dictation language.",
        );
    }
    let Ok(data) = axum::body::to_bytes(request.into_body(), MAX_BYTES).await else {
        return error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "The dictation audio block was too large.",
        );
    };
    if data.is_empty() || !data.len().is_multiple_of(2) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "No usable microphone audio arrived.",
        );
    }
    let Ok(lease) = app.admission.lease(Activity::Dictation) else {
        return error_response(
            StatusCode::CONFLICT,
            "Finish the current recording or processing before dictating.",
        );
    };
    app.admission.wait_for_timing().await;
    let cancel = CancellationToken::new();
    let _disconnect = cancel.clone().drop_guard();
    blocking(move || {
        let _lease = lease;
        let pcm: Vec<f32> = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.)
            .collect();
        if pcm.iter().all(|sample| *sample == pcm[0]) {
            return error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No speech detected. Check the microphone and try again.",
            );
        }
        let Some(models) = app.models().live_models(&cancel) else {
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                messages::SETUP_BEFORE_TRANSCRIPTION,
            );
        };
        match speakerdesk_core::import::single_voice_passage(&models, &pcm, &options.language) {
            Ok(result) if readable_words(&result.text) => {
                let needs_review = result.partial
                    || result.retry_parts.iter().any(|part| {
                        matches!(
                            part["transcription_review"]["reason"].as_str(),
                            Some("short_acoustic_context" | "possible_non_speech")
                        )
                    });
                Json(json!({"text": result.text.trim(), "partial": needs_review})).into_response()
            }
            Ok(_) => error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No words detected. Check the microphone or language and try again.",
            ),
            Err(_) => error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Dictation failed. Check local model setup and try again.",
            ),
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn next_dictation_chunk_preempts_a_running_saved_timing_pass() {
        let dir = tempfile::tempdir().unwrap();
        let app = AppState::open(dir.path()).unwrap();
        let window = app.admission.timing_window().await.unwrap();
        let timing = app.admission.lease(Activity::Timing).unwrap();
        let request = Request::post("/api/dictate")
            .body(axum::body::Body::from(vec![0u8; 32000]))
            .unwrap();
        let dictation = transcribe(
            State(app.clone()),
            Query(Options {
                language: "en".into(),
            }),
            request,
        );
        tokio::pin!(dictation);
        tokio::select! {
            biased;
            response = &mut dictation => panic!("dictation returned {} before timing yielded", response.status()),
            _ = window.cancelled() => {}
        }
        // A new timing worker cannot start while this chunk owns the child.
        drop(timing);
        assert!(app.admission.busy());
        // Silence reaches the ordinary speech check rather than a busy error.
        assert_eq!(dictation.await.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert!(!app.admission.busy());
    }

    #[tokio::test]
    async fn dictation_rejects_bad_input_and_leaves_no_jobs() {
        let dir = tempfile::tempdir().unwrap();
        let app = AppState::open(dir.path()).unwrap();
        for (language, bytes, expected) in [
            ("xx", vec![0; 64], 400),
            ("en", vec![], 400),
            ("auto", vec![0, 1, 0], 400),
            ("en", vec![0; MAX_BYTES + 2], 413),
            ("auto", vec![0; 32000], 422),
            ("en", [0, 1, 1, 1].repeat(4000), 503),
        ] {
            let response = transcribe(
                State(app.clone()),
                Query(Options {
                    language: language.into(),
                }),
                Request::post("/api/dictate")
                    .body(axum::body::Body::from(bytes))
                    .unwrap(),
            )
            .await;
            assert_eq!(response.status().as_u16(), expected);
        }
        assert!(app.store().summaries().unwrap().is_empty());
        assert!(!app.admission.busy());
    }
}
