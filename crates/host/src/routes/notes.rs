//! Notes use the same local library and write guard as transcript edits.
use super::*;
use speakerdesk_core::store::Note;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/api/notes", get(list).post(create))
        .route("/api/notes/{id}", get(read).put(write).delete(remove))
        .route("/api/vocabulary", get(vocabulary).put(set_vocabulary))
        .layer(DefaultBodyLimit::max(2 * 1024 * 1024))
}

fn conflict() -> Response {
    error_response(
        StatusCode::CONFLICT,
        "This note changed or was removed. Copy your edits before reopening it.",
    )
}

async fn list(State(app): State<AppState>) -> Response {
    blocking(move || match app.store().list_notes() {
        Ok(notes) => Json(notes).into_response(),
        Err(error) => store_failure(&error),
    })
    .await
}

async fn create(State(app): State<AppState>) -> Response {
    blocking(
        move || match random_hex(16).and_then(|id| app.store().create_note(id)) {
            Ok(note) => Json(note).into_response(),
            Err(error) => store_failure(&error),
        },
    )
    .await
}

async fn read(State(app): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    blocking(move || match app.store().note(&id) {
        Ok(Some(note)) => Json(note).into_response(),
        Ok(None) => error_response(StatusCode::NOT_FOUND, "This note is no longer available."),
        Err(error) => store_failure(&error),
    })
    .await
}

async fn write(
    State(app): State<AppState>,
    AxumPath(id): AxumPath<String>,
    bytes: Bytes,
) -> Response {
    blocking(move || {
        let Ok(note) = serde_json::from_slice::<Note>(&bytes) else {
            return error_response(StatusCode::BAD_REQUEST, messages::INVALID_REQUEST);
        };
        if note.id != id || !(0..i64::MAX).contains(&note.revision)
            || note.body.links.iter().any(|l| l.marker.is_empty() || l.marker.len() > 64 || l.sample > (1 << 53) - 1)
        {
            return error_response(StatusCode::BAD_REQUEST, messages::INVALID_REQUEST);
        }
        let mut store = app.store();
        match store.save_note(&note) {
            Ok(false) => {
                // A lost response can leave the editor retrying a successful write.
                if !matches!(store.note(&id), Ok(Some(current)) if current.revision == note.revision + 1 && current.body == note.body) {
                    return conflict();
                }
            }
            Err(error) => return store_failure(&error),
            Ok(true) => {}
        }
        Json(json!({"revision": note.revision + 1})).into_response()
    }).await
}

#[derive(Deserialize)]
struct Version {
    revision: i64,
}

async fn remove(
    State(app): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Query(version): Query<Version>,
) -> Response {
    blocking(move || {
        let mut store = app.store();
        match store.note(&id) {
            Err(error) => return store_failure(&error),
            Ok(Some(current)) if current.revision == version.revision => {}
            _ => return conflict(),
        }
        if crate::recovery::RecoveryStore::open(app.data_dir())
            .and_then(|s| s.discard_job(&id))
            .is_err()
        {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Could not remove private drafts. Retry Delete.",
            );
        }
        match store.delete_note(&id, version.revision) {
            Ok(true) => Json(json!({"deleted":true})).into_response(),
            Ok(false) => conflict(),
            Err(error) => store_failure(&error),
        }
    })
    .await
}

const VOCABULARY: &str = "writing_vocabulary";

async fn vocabulary(State(app): State<AppState>) -> Response {
    blocking(move || match app.store().preference(VOCABULARY) {
        Ok(value) => Json(json!({"terms":value.unwrap_or_default()})).into_response(),
        Err(error) => store_failure(&error),
    })
    .await
}

#[derive(Deserialize)]
struct Vocabulary {
    terms: String,
}

async fn set_vocabulary(State(app): State<AppState>, bytes: Bytes) -> Response {
    let Ok(data) = serde_json::from_slice::<Vocabulary>(&bytes) else {
        return error_response(StatusCode::BAD_REQUEST, messages::INVALID_REQUEST);
    };
    if data.terms.lines().count() > 100 || data.terms.lines().any(|line| line.chars().count() > 120)
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "Use up to 100 lines of 120 characters each.",
        );
    }
    blocking(
        move || match app.store().set_preference(VOCABULARY, &data.terms) {
            Ok(()) => Json(json!({"terms":data.terms})).into_response(),
            Err(error) => store_failure(&error),
        },
    )
    .await
}
