//! Personal writing is independent of recording lifetimes and transcript exports.
use super::{SqliteJobStore, unix_time};
use crate::error::StoreError;
use crate::ids::JobId;
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoteLink {
    pub marker: String,
    pub recording: JobId,
    pub sample: u64,
}

#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoteBody {
    pub text: String,
    pub links: Vec<NoteLink>,
    /// Dictation awaiting explicit insertion after its destination changed.
    pub pending: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Note {
    pub id: String,
    pub revision: i64,
    pub body: NoteBody,
}

#[derive(Debug, Serialize)]
pub struct NoteSummary {
    pub id: String,
    pub title: String,
    pub updated: f64,
}

impl SqliteJobStore {
    pub fn list_notes(&self) -> Result<Vec<NoteSummary>, StoreError> {
        Ok(self
            .connection
            .prepare(
                "SELECT id, substr(trim(json_extract(body, '$.text')), 1, 100), updated
             FROM notes ORDER BY updated DESC, id",
            )?
            .query_map([], |row| {
                Ok(NoteSummary {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    updated: row.get(2)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?)
    }

    pub fn note(&self, id: &str) -> Result<Option<Note>, StoreError> {
        let row = self
            .connection
            .query_row(
                "SELECT revision, body FROM notes WHERE id=?1",
                [id],
                |row| Ok((row.get(0)?, row.get::<_, String>(1)?)),
            )
            .optional()?;
        row.map(|(revision, body)| {
            Ok(Note {
                id: id.to_owned(),
                revision,
                body: serde_json::from_str(&body)
                    .map_err(|e| StoreError::message(e.to_string()))?,
            })
        })
        .transpose()
    }

    pub fn create_note(&mut self, id: String) -> Result<Note, StoreError> {
        let body = NoteBody::default();
        self.connection.execute(
            "INSERT INTO notes (id, revision, updated, body) VALUES (?1, 0, ?2, ?3)",
            params![id, unix_time(), encode(&body)?],
        )?;
        Ok(Note {
            id,
            revision: 0,
            body,
        })
    }

    pub fn save_note(&mut self, note: &Note) -> Result<bool, StoreError> {
        Ok(self.connection.execute(
            "UPDATE notes SET revision=revision+1, updated=?1, body=?2 WHERE id=?3 AND revision=?4",
            params![unix_time(), encode(&note.body)?, note.id, note.revision],
        )? == 1)
    }

    pub fn delete_note(&mut self, id: &str, revision: i64) -> Result<bool, StoreError> {
        Ok(self.connection.execute(
            "DELETE FROM notes WHERE id=?1 AND revision=?2",
            params![id, revision],
        )? == 1)
    }
}

fn encode(body: &NoteBody) -> Result<String, StoreError> {
    serde_json::to_string(body).map_err(|e| StoreError::message(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{JobStore, migrations};

    #[test]
    fn notes_upgrade_reopen_and_reject_stale_writes_without_creating_jobs() {
        let file =
            std::env::temp_dir().join(format!("speakerdesk-notes-{}.sqlite", uuid::Uuid::new_v4()));
        {
            let mut connection = rusqlite::Connection::open(&file).unwrap();
            migrations().to_version(&mut connection, 4).unwrap();
            connection
                .execute("INSERT INTO preferences VALUES ('theme','dark')", [])
                .unwrap();
        }
        let mut store = SqliteJobStore::open(&file).unwrap();
        assert_eq!(store.preference("theme").unwrap().as_deref(), Some("dark"));
        let id = "a".repeat(32);
        let mut note = store.create_note(id.clone()).unwrap();
        assert!(note.body.text.is_empty());
        note.body.text = "Wednesday ⟦00:01.125⟧".into();
        note.body.links.push(NoteLink {
            marker: "⟦00:01.125⟧".into(),
            recording: JobId::parse("b".repeat(32)).unwrap(),
            sample: 18000,
        });
        note.body.pending = Some("Retained words".into());
        assert!(store.save_note(&note).unwrap());
        drop(store);
        let mut store = SqliteJobStore::open(&file).unwrap();
        assert!(store.summaries().unwrap().is_empty());
        assert_eq!(store.list_notes().unwrap()[0].title, note.body.text);
        assert!(!store.save_note(&note).unwrap());
        assert!(!store.delete_note(&id, 0).unwrap());
        let saved = store.note(&id).unwrap().unwrap();
        assert_eq!(saved.body, note.body);
        assert!(store.delete_note(&id, saved.revision).unwrap());
        assert!(!store.save_note(&saved).unwrap());
        drop(store);
        std::fs::remove_file(file).unwrap();
    }
}
