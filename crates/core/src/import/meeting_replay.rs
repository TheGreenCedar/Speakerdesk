//! Deterministic import replay. The diarizer reuses channels and the
//! scripted voice model identifies each speaker from a PCM marker.
use super::{
    pipeline::{ImportAudio, run},
    tests::Scripted,
    *,
};
use crate::{
    ipc::VoiceEmbedding,
    voice::{ClipEmbedding, VoiceModel},
};
use std::borrow::Cow;

struct Room(Vec<f32>);
impl ImportAudio for Room {
    fn samples(&self) -> usize {
        self.0.len()
    }
    fn read(&self, start: usize, end: usize) -> Result<Cow<'_, [f32]>, ImportError> {
        assert!(end - start <= 28 * 16_000);
        Ok(Cow::Borrowed(&self.0[start..end]))
    }
    fn diarize<M: Models + ?Sized>(&self, _: &M) -> Result<Vec<Turn>, ImportError> {
        Ok((0..18).map(|i| turn(i % 8, start(i))).collect())
    }
}
fn start(i: usize) -> usize {
    (i / 3 * 20).saturating_sub(4) + 6 + 4 * (i % 3)
}
fn turn(id: usize, at: usize) -> Turn {
    Turn {
        speaker: format!("speaker_{id}"),
        start: at as f64,
        end: (at + 3) as f64,
    }
}
fn embedding(pcm: &[f32]) -> VoiceEmbedding {
    let mut vector = vec![0.; 192];
    vector[(pcm[0] * 32.).round() as usize] = 1.;
    VoiceEmbedding {
        #[cfg(target_os = "linux")]
        model: VoiceModel::new(
            "PalabraAI/redimnet2",
            crate::voice::LINUX_VOICE_REVISION,
            "89c532e48539bebddc168e773cdcbf014b1941043c50d0a4ff7ccd1139efa5f1",
            192,
            16000,
        )
        .unwrap(),
        #[cfg(not(target_os = "linux"))]
        model: VoiceModel::new(
            "aufklarer/ReDimNet2-B6-CoreML",
            "112dd8f4f836abdf8a420e66a5e2885cf8ec64ab:sd-pcm-v1:native-coreml-v1:CPU_AND_GPU",
            "cf8cc300e240efaed56cb931bd7715ded41b66bf55af7e9a19d0b17e7fe986c9",
            192,
            16000,
        )
        .unwrap(),
        clip: ClipEmbedding {
            vector,
            clean: true,
        },
    }
}

fn crowded_room() -> (Room, Vec<(usize, usize)>) {
    let mut source = Room(vec![0.; 120 * 16000]);
    let speech: Vec<_> = (0..18)
        .map(|i| {
            let a = start(i) * 16000;
            let b = a + 48000;
            for (j, sample) in source.0[a..b].iter_mut().enumerate() {
                *sample = (i % 9 + 1) as f32 / 32. + (j % 7) as f32 / 1000.;
            }
            // Keep the padded speech crop within its observed solo interval.
            (a + 4800, b - 4800)
        })
        .collect();
    (source, speech)
}

#[test]
fn ninth_person_returns_after_resume_without_inheriting_a_channel_name() {
    let (source, speech) = crowded_room();
    let mut models = Scripted::new((0..3).map(|i| turn(i, start(i))).collect(), speech.clone());
    models.voice = Some(embedding);
    let mut checkpoint = None;
    let interrupted = run(&models, &source, "en", None, None, &mut |p| {
        if p.rows.iter().any(|row| !row.text.is_empty()) {
            let mut rows = p.rows.to_vec();
            rows[0].text = "Corrected words".into();
            rows[0].protected_fields = Some(vec!["text".into()]);
            let mut speakers = p.speakers.clone();
            speakers.insert("speaker_0".into(), "Ada".into());
            speakers.insert("speaker_8".into(), "Ben".into());
            checkpoint = Some(ImportResume {
                plan: p.plan.clone(),
                plan_sha256: p.plan_sha256.into(),
                next_work: p.next_work,
                document: Document {
                    schema_version: 1,
                    speakers,
                    segments: rows,
                    diarization: p.diarization.to_vec(),
                    provenance: Some(p.provenance.clone()),
                    warnings: p.warnings.to_vec(),
                    rest: Default::default(),
                    edited_at: None,
                },
            });
            return Err(ImportError::new("interrupt"));
        }
        Ok(p.rows.to_vec())
    });
    assert_eq!(interrupted.unwrap_err().message, "interrupt");
    let saved: ImportResume =
        serde_json::from_slice(&serde_json::to_vec(&checkpoint.unwrap()).unwrap()).unwrap();
    assert_eq!(saved.plan.diarization[8]["speaker"], "speaker_8");
    assert_eq!(saved.plan.diarization[8]["channel"], "speaker_2");
    assert_eq!(saved.plan.diarization[9]["speaker"], "speaker_0");
    // No embedding or channel outputs on resume.
    let fresh = Scripted::new(Vec::new(), speech);
    let doc = run(&fresh, &source, "en", None, Some(&saved), &mut |p| {
        Ok(p.rows.to_vec())
    })
    .unwrap();
    let reopened: Document = serde_json::from_slice(&serde_json::to_vec(&doc).unwrap()).unwrap();
    assert_eq!(reopened.diarization, saved.plan.diarization);
    for format in ["txt", "srt", "vtt", "json"] {
        let body = export::export(&reopened, format).unwrap().body;
        for needle in ["Ada", "Ben", "Corrected words"] {
            assert!(body.contains(needle), "{format}: {body}");
        }
        assert!(!body.contains("vector"));
    }
}

#[test]
fn finished_recording_preserves_the_original_speech_and_skips_edits_or_missing_bindings() {
    use crate::{
        audio::{RecordingReader, RecordingWriter},
        document::Job,
        live::finish_speaker_tracks,
    };
    use serde_json::json;
    let (source, speech) = crowded_room();
    let mut models = Scripted::new((0..3).map(|i| turn(i, start(i))).collect(), speech);
    models.voice = Some(embedding);
    let path = std::env::temp_dir().join(format!("speakerdesk-{}.wav", uuid::Uuid::new_v4()));
    RecordingWriter::create(&path)
        .unwrap()
        .write_samples(&source.0)
        .unwrap();
    let reader = RecordingReader::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();

    let snapshot = recording_snapshot();
    let job: Job = serde_json::from_value(snapshot.clone()).unwrap();
    let next = finish_speaker_tracks(&models, &reader, &job)
        .unwrap()
        .unwrap();
    let reopened = crate::transcript::validate(&json!(next), 120.).unwrap();
    let rows = &reopened.segments;
    assert_eq!(rows[8].speaker, "speaker_8");
    assert_eq!(rows[9].speaker, rows[0].speaker);
    assert_eq!(
        rows[8].rest["initial_speaker_activity"]["regions"][0]["speakers"][0],
        "speaker_0"
    );
    assert_eq!(reopened.diarization[8]["source"], "microphone");
    for (before, after) in job.document.unwrap().segments.iter().zip(rows) {
        assert_eq!(after.text, before.text);
        assert_eq!(after.language_detection, before.language_detection);
        assert_eq!((after.start, after.end), (before.start, before.end));
    }
    for format in ["txt", "srt", "vtt", "json"] {
        let body = export::export(&reopened, format).unwrap().body;
        assert!(
            body.contains("Speaker 9") && body.contains("Phrase 8"),
            "{format}"
        );
    }
    // A brief observation outside the new speech ranges must not
    // inherit an unrelated track that now has the same number.
    for (seconds, spoken, accepted) in [(1, 1, true), (3, 1, true), (3, 2, false), (3, 3, false)] {
        let mut extra = snapshot.clone();
        let mut tail = extra["document"]["segments"][0].clone();
        tail["id"] = json!("tail");
        tail["canonical_utterance_id"] = json!("tail");
        tail["start"] = json!(116);
        tail["end"] = json!(116 + seconds);
        tail["start_sample"] = json!(116 * 16000);
        tail["end_sample"] = json!((116 + seconds) * 16000);
        tail["speaker_activity"]["observed_end_sample"] = tail["end_sample"].clone();
        tail["speaker_activity"]["regions"][0]["start_sample"] = tail["start_sample"].clone();
        tail["speaker_activity"]["regions"][0]["end_sample"] = json!((116 + spoken) * 16000);
        if seconds > spoken {
            tail["speaker_activity"]["regions"]
                .as_array_mut()
                .unwrap()
                .push(json!({
                    "start_sample":(116+spoken)*16000,"end_sample":(116+seconds)*16000,"speakers":[]
                }));
        }
        extra["document"]["segments"]
            .as_array_mut()
            .unwrap()
            .push(tail);
        let job: Job = serde_json::from_value(extra).unwrap();
        let updated = finish_speaker_tracks(&models, &reader, &job).unwrap();
        assert_eq!(updated.is_some(), accepted);
        if let Some(doc) = updated {
            let tail = doc.segments.last().unwrap();
            assert_eq!(tail.speaker, "unassigned");
            assert_eq!(
                tail.rest["initial_speaker_activity"]["regions"][0]["speakers"][0],
                "speaker_0"
            );
        }
    }
    // The diarizer can put consecutive speakers in one long untimed
    // passage. Preserve that passage without attributing particular words.
    let mut shared = snapshot.clone();
    let rows = shared["document"]["segments"].as_array_mut().unwrap();
    let second = rows.remove(1);
    let first = &mut rows[0];
    first["end"] = second["end"].clone();
    first["end_sample"] = second["end_sample"].clone();
    first["speaker_activity"]["observed_end_sample"] = second["end_sample"].clone();
    first["speaker_activity"]["regions"][0]["end_sample"] = second["end_sample"].clone();
    let job: Job = serde_json::from_value(shared).unwrap();
    let doc = finish_speaker_tracks(&models, &reader, &job)
        .unwrap()
        .unwrap();
    let first = &doc.segments[0];
    assert_eq!(first.text, "Phrase 0");
    assert_eq!(first.speaker, "multiple_speakers");
    assert_eq!(
        first.rest["source_speaker_candidates"],
        json!(["speaker_0", "speaker_1"])
    );
    assert!(first.reading_turns.is_none() && first.reading_turn_provenance.is_none());

    for (pointer, value) in [
        ("/sources", json!(["microphone", "system"])),
        ("/document/speakers/speaker_0", json!("Ada")),
        ("/document/segments/0/protected_fields", json!(["speaker"])),
        ("/document/segments/0/deleted", json!(true)),
        (
            "/document/segments/0/language_detection/context_evidence",
            json!({}),
        ),
        ("/document/segments/0/stream_generation", json!(1)),
        (
            "/document/segments/0/speaker_activity/regions/0/speakers",
            json!(["speaker_0", "speaker_1"]),
        ),
        ("/voice_checks", json!({"speaker_1":{"status":"matched"}})),
        ("/duration", json!(119.0)),
    ] {
        let mut changed = snapshot.clone();
        let (root, key) = pointer.rsplit_once('/').unwrap();
        changed.pointer_mut(root).unwrap()[key] = value;
        let job: Job = serde_json::from_value(changed).unwrap();
        assert!(
            finish_speaker_tracks(&models, &reader, &job)
                .unwrap()
                .is_none(),
            "{pointer}"
        );
    }
}

fn recording_snapshot() -> serde_json::Value {
    use serde_json::json;
    let speakers = (0..8)
        .map(|i| (format!("speaker_{i}"), format!("Speaker {}", i + 1)))
        .collect::<std::collections::BTreeMap<_, _>>();
    let segments:Vec<_> = (0..18).map(|i| {
        let at = start(i);
        let (a,b) = (at*16000,(at+3)*16000);
        let channel = format!("speaker_{}", i%8);
        json!({
            "id": format!("row{i}"), "canonical_utterance_id":format!("row{i}"), "text": format!("Phrase {i}"),
            "start": at, "end":at+3, "start_sample":a, "end_sample":b,
            "speaker":channel, "speaker_candidates":[channel], "source_speaker_candidates":[channel],
            "canonical_state":"sealed", "finalized":true, "stream_generation":0,
            "machine_revision":1,"audio_revision":1,
            "language":"en", "language_detection":{"language":"en"},
            "speaker_activity":{"audio_revision":1, "observed_end_sample":b, "regions":[{"start_sample":a,"end_sample":b,"speakers":[channel]}]}
        })
    }).collect();
    json!({
        "id":"a".repeat(32),"kind":"meeting","name":"Room","status":"ready","language":"en",
        "created":1.,"updated":1.,"source_file":"audio.wav","duration":120.,"sources":["microphone"],
        "document":{"schema_version":1,"provenance":{"kind":"local_inference","mode":"live_phrase_windows"},"speakers":speakers,"segments":segments}
    })
}

#[test]
fn live_tracker_waits_for_context_and_repeated_voices_then_keeps_the_other_input_intact() {
    use crate::{
        audio::{RecordingReader, RecordingWriter},
        document::Job,
        live::SpeakerTracker,
    };
    use serde_json::json;
    let (mut source, speech) = crowded_room();
    source.0.resize(124 * 16_000, 0.);
    let mut models = Scripted::new((0..3).map(|i| turn(i, start(i))).collect(), speech);
    models.voice = Some(embedding);
    let path = std::env::temp_dir().join(format!("speakerdesk-{}.wav", uuid::Uuid::new_v4()));
    RecordingWriter::create(&path)
        .unwrap()
        .write_samples(&source.0)
        .unwrap();
    let reader = RecordingReader::open(&path).unwrap();
    std::fs::remove_file(path).unwrap();

    let mut snapshot = recording_snapshot();
    snapshot["sources"] = json!(["microphone", "system"]);
    snapshot["capture_source_catalog"] = json!({"schema_version":1});
    snapshot["status"] = json!("recording");
    let doc = &mut snapshot["document"];
    let mut mic = doc["segments"][0].clone();
    mic["id"] = json!("mic");
    mic["canonical_utterance_id"] = json!("mic");
    mic["capture_source"] =
        json!({"source_id":"microphone_clean","source_revision":1,"catalog_sha256":"same"});
    doc["speakers"] = json!({"speaker_0":"Speaker 1"});
    for (i, row) in doc["segments"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        let id = format!("speaker_{}", 32 + i % 8);
        row["capture_source"] =
            json!({"source_id":"system","source_revision":1,"catalog_sha256":"same"});
        row["speaker"] = json!(id);
        row["speaker_candidates"] = json!([id]);
        row["source_speaker_candidates"] = json!([id]);
        row["speaker_activity"]["regions"][0]["speakers"] = json!([id]);
    }
    for n in 0..8 {
        doc["speakers"][format!("speaker_{}", 32 + n)] = json!(format!("Speaker {}", n + 2));
    }
    doc["segments"].as_array_mut().unwrap().insert(0, mic);
    let mut job: Job = serde_json::from_value(snapshot).unwrap();
    let mut tracker = SpeakerTracker::default();
    let open = |row: &crate::document::Segment| {
        assert_eq!(row.capture_source.as_ref().unwrap()["source_id"], "system");
        Some(&reader)
    };
    for _ in 0..5 {
        let (worked, proposal) = tracker.step(&models, &job, open).unwrap();
        assert!(worked && proposal.is_none());
    }
    // All voice audio is present, but the sixth window has no right context yet.
    assert_eq!(tracker.step(&models, &job, open).unwrap(), (false, None));
    job.duration = Some(124.);
    job.status = "paused".into();
    let mut interrupted = job.clone();
    interrupted
        .extra
        .insert("live_stream_generation".into(), json!(1));
    assert_eq!(
        tracker.step(&models, &interrupted, open).unwrap(),
        (false, None)
    );
    let mut stale = job.clone();
    stale.document.as_mut().unwrap().segments[2]
        .capture_source
        .as_mut()
        .unwrap()["catalog_sha256"] = json!("other");
    assert_eq!(tracker.step(&models, &stale, open).unwrap(), (false, None));
    let proposal = tracker.step(&models, &job, open).unwrap().1.unwrap();
    assert_eq!(
        proposal.segments[0],
        job.document.as_ref().unwrap().segments[0]
    );
    assert_eq!(proposal.segments[1].speaker, "speaker_32");
    assert_eq!(proposal.segments[9].speaker, "speaker_40");
    assert_eq!(proposal.segments[10].speaker, "speaker_32");
    assert_eq!(proposal.speakers["speaker_40"], "Speaker 10");
    assert!(proposal.diarization.iter().all(|t| t["source"] == "system"));
    assert_eq!(proposal.diarization[8]["speaker"], "speaker_40");
    let mut finished = job.clone();
    finished.status = "ready".into();
    finished.duration = Some(120.);
    assert!(
        SpeakerTracker::finish(&models, &finished, open)
            .unwrap()
            .is_none()
    );
    job.status = "recording".into();
    job.document = Some(proposal);
    assert_eq!(tracker.step(&models, &job, open).unwrap(), (false, None));
    let saved = crate::transcript::validate(&json!(job.document), 124.).unwrap();
    assert_eq!(saved.segments[9].speaker, "speaker_40");
    for format in ["txt", "srt", "vtt", "json"] {
        let body = export::export(&saved, format).unwrap().body;
        assert!(
            body.contains("Speaker 10") && body.contains("Phrase 8") && !body.contains("vector")
        );
    }
}
