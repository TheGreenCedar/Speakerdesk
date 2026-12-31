//! Real router and SQLite lifecycle with scripted audio, not acoustic quality proof.
use std::{
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use serde_json::{Value, json};
use speakerdesk_core::{
    audio,
    document::{Document, Job},
    ids::JobId,
    import::PassageCandidate,
    ipc::SeparatedAudio,
    separation::{CandidateVoice, MODEL},
    store::{JobStore, SqliteJobStore},
    voice,
};
use speakerdesk_host::routes::{AppState, ApplicationModels};
use tokio_util::sync::CancellationToken;

const JOB: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const INTERRUPTED: &str = "cccccccccccccccccccccccccccccccc";
const SEPARATION_STOPPED: &str = "Voice separation stopped. Existing words and audio are retained.";

const ORIGINAL: &str = "send the draft after lunch";
const PAIR: [&str; 2] = ["send the draft", "after lunch"];
const TRIO: [&str; 3] = ["send the draft", "after lunch", "sounds good"];

// Different tones on the PCM16 grid let us check exact crops after a WAV round trip.
fn tone(channel: usize, i: usize) -> f32 {
    let hz = [173., 293., 389.][channel];
    let phase = std::f64::consts::TAU * hz * i as f64 / 16000.;
    let gain = if channel == 0 { -8192. } else { 8192. };
    (phase.cos() * gain).round() as f32 / 32768.
}

fn track(channel: usize, len: usize) -> Vec<f32> {
    (0..len).map(|i| tone(channel, i)).collect()
}

struct Replay {
    entered: AtomicBool,
    release: (Mutex<bool>, Condvar),
    fail: bool,
    retried: AtomicBool,
    document: Option<Document>,
    available: bool,
    empty_voice: bool,
    missing_speech: bool,
    calls: AtomicUsize,
    identity: Option<Arc<IdentityReplay>>,
}

struct IdentityReplay {
    entered: AtomicBool,
    release: (Mutex<bool>, Condvar),
    child_loss: bool,
}

fn separated_policy() -> voice::separation::Policy {
    voice::separation::Policy {
        separator_model: MODEL.into(),
        calibration: voice::Calibration::new(
            voice::VoiceModel::new("mounted-fixture", "r1", "a".repeat(64), 3, 16000).unwrap(),
            "synthetic-separated-route-test",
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

impl Replay {
    fn new(blocked: bool, fail: bool) -> Self {
        Self {
            entered: AtomicBool::new(false),
            release: (Mutex::new(!blocked), Condvar::new()),
            fail,
            retried: AtomicBool::new(false),
            document: None,
            available: true,
            empty_voice: false,
            missing_speech: false,
            calls: AtomicUsize::new(0),
            identity: None,
        }
    }
    fn release_separation(&self) {
        *self.release.0.lock().unwrap() = true;
        self.release.1.notify_all();
    }
    fn release(&self) {
        self.release_separation();
        if let Some(identity) = &self.identity {
            *identity.release.0.lock().unwrap() = true;
            identity.release.1.notify_all();
        }
    }
}

impl ApplicationModels for Replay {
    fn infer(&self, _: &Job, _: &CancellationToken) -> Result<Document, String> {
        Ok(self
            .document
            .clone()
            .expect("manual separation never reruns the import"))
    }
    fn separation_available(&self) -> bool {
        self.available
    }
    fn separated_voice_policy(&self, _separator: &str) -> Option<voice::separation::Policy> {
        self.identity.as_ref().map(|_| separated_policy())
    }
    fn separate_passage_with_evidence(
        &self,
        pcm: &[f32],
        language: &str,
        cancellation: &CancellationToken,
    ) -> Result<speakerdesk_core::separation::SeparatedVoices, String> {
        self.separate_passage(pcm, language, cancellation)
            .map(|(audio, voices)| {
                let mut ranges = std::array::from_fn(|_| vec![(0, pcm.len())]);
                if self.missing_speech {
                    ranges[1].clear();
                }
                (audio, voices, ranges)
            })
    }
    fn embed_live_voice(
        &self,
        pcm: &[f32],
        cancellation: &CancellationToken,
    ) -> Result<speakerdesk_core::ipc::VoiceEmbedding, speakerdesk_core::error::ChildError> {
        let replay = self.identity.as_ref().expect("qualified route replay");
        replay.entered.store(true, Ordering::SeqCst);
        let mut released = replay.release.0.lock().unwrap();
        while !*released {
            released = replay.release.1.wait(released).unwrap();
        }
        if cancellation.is_cancelled() {
            return Err(speakerdesk_core::error::ChildError::Cancelled);
        }
        if replay.child_loss {
            return Err(speakerdesk_core::error::ChildError::ProcessLost {
                message: "scripted embedding child loss".into(),
            });
        }
        Ok(speakerdesk_core::ipc::VoiceEmbedding {
            model: separated_policy().calibration.model,
            clip: voice::ClipEmbedding {
                clean: true,
                vector: if pcm[0] < 0. {
                    vec![1., 0., 0.]
                } else {
                    vec![0., 1., 0.]
                },
            },
        })
    }
    fn separate_three_passage(
        &self,
        pcm: &[f32],
        language: &str,
        _: &CancellationToken,
    ) -> Result<speakerdesk_core::separation::SeparatedVoices<3>, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok((
            SeparatedAudio {
                model: speakerdesk_core::separation::THREE_MODEL.into(),
                channels: std::array::from_fn(|i| track(i, pcm.len())),
            },
            std::array::from_fn(|i| CandidateVoice {
                text: if self.empty_voice && i == 2 {
                    String::new()
                } else {
                    TRIO[i].into()
                },
                language: language.into(),
                review: false,
                transcription_review: None,
            }),
            std::array::from_fn(|_| vec![(0, pcm.len())]),
        ))
    }
    fn separate_passage(
        &self,
        pcm: &[f32],
        language: &str,
        _: &CancellationToken,
    ) -> Result<(SeparatedAudio, [CandidateVoice; 2]), String> {
        assert_eq!(pcm.len(), 32000);
        assert_eq!(language, "en");
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.entered.store(true, Ordering::SeqCst);
        let mut released = self.release.0.lock().unwrap();
        while !*released {
            released = self.release.1.wait(released).unwrap();
        }
        if self.fail {
            return Err("scripted model failure".into());
        }
        Ok((
            SeparatedAudio {
                model: MODEL.into(),
                channels: std::array::from_fn(|i| track(i, pcm.len())),
            },
            std::array::from_fn(|channel| CandidateVoice {
                text: if self.empty_voice && channel == 1 {
                    String::new()
                } else {
                    PAIR[channel].into()
                },
                language: "en".into(),
                review: false,
                transcription_review: None,
            }),
        ))
    }
    fn retry_passage(
        &self,
        pcm: &[f32],
        language: &str,
        _: Option<&str>,
        _: &CancellationToken,
    ) -> Result<PassageCandidate, String> {
        assert_eq!(
            pcm,
            &track(0, 32000)[40000 - 32062..56000 - 32062],
            "retry must crop Voice A, using its local clock"
        );
        self.retried.store(true, Ordering::SeqCst);
        Ok(PassageCandidate {
            start: 0.,
            end: 1.,
            text: "retried voice A".into(),
            language: language.into(),
            review: false,
            partial: false,
            transcription_review: None,
            retry_parts: Vec::new(),
        })
    }
}

struct ReleaseOnDrop(Arc<Replay>);
impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.0.release();
    }
}

struct Host {
    state: AppState,
    client: reqwest::Client,
    base: String,
    shutdown: tokio::sync::oneshot::Sender<()>,
    server: tokio::task::JoinHandle<Result<(), std::io::Error>>,
}

impl Host {
    async fn start(state: AppState) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = speakerdesk_host::router(state.clone());
        let (shutdown, signal) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = signal.await;
                })
                .await
        });
        Self {
            state,
            client: reqwest::Client::builder()
                .pool_max_idle_per_host(0)
                .build()
                .unwrap(),
            base,
            shutdown,
            server,
        }
    }
    async fn request(
        &self,
        method: reqwest::Method,
        suffix: &str,
        body: Option<Value>,
    ) -> reqwest::Response {
        let mut request = self
            .client
            .request(method, format!("{}/api/jobs/{JOB}{suffix}", self.base))
            .header(speakerdesk_host::http::token_header(), self.state.token());
        if let Some(body) = body {
            request = request.json(&body);
        }
        request.send().await.unwrap()
    }
    async fn job(&self) -> Value {
        self.request(reqwest::Method::GET, "", None)
            .await
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap()
    }
    async fn begin(&self) -> Value {
        let job = self.job().await;
        let response = self
            .request(
                reqwest::Method::POST,
                "/separation",
                Some(json!({"revision":job["revision"],"segment_id":"mixed"})),
            )
            .await;
        assert_eq!(response.status(), 202);
        response.json().await.unwrap()
    }
    async fn post(&self, suffix: &str, expected: u16) -> Value {
        let response = self.request(reqwest::Method::POST, suffix, None).await;
        assert_eq!(response.status(), expected, "{}", suffix);
        response.json().await.unwrap()
    }
    async fn check_exports(&self, words: &[&str]) {
        for kind in ["txt", "srt", "vtt", "json"] {
            let body = self
                .request(reqwest::Method::GET, &format!("/export/{kind}"), None)
                .await
                .error_for_status()
                .unwrap()
                .text()
                .await
                .unwrap();
            assert!(!body.contains(ORIGINAL), "{kind}");
            assert!(!body.contains("[Needs review"), "{kind}");
            let mut remaining = body.as_str();
            for (label, text) in ["Voice A", "Voice B", "Voice C"].iter().zip(words) {
                let expected = if kind == "json" {
                    text.to_string()
                } else {
                    format!("{label}: {text}")
                };
                remaining = remaining
                    .split_once(&expected)
                    .unwrap_or_else(|| panic!("{kind} missing {expected} in order"))
                    .1;
            }
        }
    }
    async fn stop(self) {
        let _ = self.shutdown.send(());
        tokio::time::timeout(Duration::from_secs(3), self.server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}

fn fixture(root: &Path, half_sample_start: bool, voices: usize) -> AppState {
    let state = AppState::open(root).unwrap();
    let start = if half_sample_start {
        2. + 1. / 256.
    } else {
        2.
    };
    let end = start + 2.;
    let origin = (start * 16000_f64).round_ties_even() as usize;
    let limit = origin + 32000;
    let job: Job = serde_json::from_value(json!({
        "id":JOB,"name":"overlap","status":"ready","language":"en","duration":6.,
        "created":0.,"updated":0.,"revision":7,"document":{
            "speakers":{"speaker_0":"Ada","speaker_1":"Bea","multiple_speakers":"Overlapping speakers"},
            "segments":[{
                "id":"mixed","start":start,"end":end,"speaker":"multiple_speakers","text":ORIGINAL,
                "machine_revision":2,"audio_revision":0,
                "speaker_activity":{"audio_revision":0,"observed_end_sample":limit,"regions":[{
                    "start_sample":origin,"end_sample":limit,"speakers":["speaker_0","speaker_1"]
                }]}
            },{"id":"adjacent","start":4.1,"end":6.,"speaker":"speaker_0","text":"adjacent words"}]
        }
    })).unwrap();
    let folder = root.join(JOB);
    std::fs::create_dir_all(&folder).unwrap();
    let mut writer = audio::RecordingWriter::create(folder.join("audio.wav")).unwrap();
    let mut recording = track(0, 96000);
    for (i, sample) in recording[origin..limit].iter_mut().enumerate() {
        *sample = (0..voices).map(|channel| tone(channel, i)).sum();
    }
    writer.write_samples(&recording).unwrap();
    state.insert_job(job);
    state
}

fn published<'a>(job: &'a Value, words: &[&str]) -> &'a str {
    let rows = job["document"]["segments"].as_array().unwrap();
    assert!(
        rows.iter()
            .all(|row| row.get("separation_candidate").is_none())
    );
    assert_eq!(rows.len(), words.len() + 1);
    assert!(job.get("separation_error").is_none());
    let episode = rows[0]["separation"]["episode_id"].as_str().unwrap();
    for (channel, text) in words.iter().enumerate() {
        let row = &rows[channel];
        assert_eq!(row["separation"]["episode_id"], episode);
        assert_eq!(row["separation"]["channel"], channel);
        assert_eq!(row["separation"]["original_id"], "mixed");
        assert_eq!(row["text"], *text);
        assert_eq!(row["speaker"], "unassigned");
        assert_eq!(row["review"], false);
        assert_eq!(row["voice_eligible"], false);
        assert!(row.get("speaker_activity").is_none());
        assert!(row.get("alignment").is_none());
        assert!(row.get("reading_turns").is_none());
    }
    assert_eq!(rows.last().unwrap()["id"], "adjacent");
    episode
}

fn segment<'a>(job: &'a Value, id: &str) -> &'a Value {
    job["document"]["segments"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == id)
        .unwrap()
}

fn stored(root: &Path) -> Job {
    SqliteJobStore::open(root.join("speakerdesk.sqlite"))
        .unwrap()
        .get(&JobId::parse(JOB).unwrap(), false)
        .unwrap()
        .unwrap()
}

fn automatic_fixture(root: &Path, blocked: bool, mode: &str) -> (AppState, Arc<Replay>) {
    let state = fixture(root, false, 2);
    let mut job = stored(root);
    let mut document = job.document.take().unwrap();
    if mode == "protected" {
        document.segments[0].protected_fields = Some(vec!["text".into()]);
    }
    job.status = "uploaded".into();
    state.insert_job(job);
    state.set_issues(Vec::new());
    let mut replay = Replay::new(blocked, mode == "failure");
    replay.document = Some(document);
    replay.available = mode != "unavailable";
    replay.missing_speech = mode == "missing_speech";
    replay.empty_voice = mode == "empty_voice";
    let replay = Arc::new(replay);
    state.set_models(replay.clone());
    (state, replay)
}

async fn wait_separation(replay: &Replay) {
    tokio::time::timeout(Duration::from_secs(3), async {
        while !replay.entered.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn automatic_import_separation_preserves_protection_cancellation_and_unrelated_edits() {
    for mode in [
        "protected",
        "unavailable",
        "edit",
        "cancel",
        "stale_generation",
        "failure",
        "empty_voice",
        "missing_speech",
        "unrelated",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let skip = matches!(mode, "protected" | "unavailable");
        let (state, replay) = automatic_fixture(temp.path(), !skip, mode);
        let _release_on_failure = ReleaseOnDrop(replay.clone());
        let host = Host::start(state).await;
        host.post("/run", 202).await;
        if !skip {
            wait_separation(&replay).await;
            match mode {
                "edit" => {
                    let response = host.request(reqwest::Method::PATCH, "/segments/mixed", Some(json!({"segment_revision":2,"changes":{"text":"my concurrent correction"}}))).await;
                    assert_eq!(response.status(), 200);
                }
                "cancel" => {
                    let cancelled = host.post("/cancel", 200).await;
                    assert!(cancelled.get("passage_separation").is_none());
                    assert_eq!(cancelled["message"], SEPARATION_STOPPED);
                }
                "stale_generation" => {
                    let mut current = stored(temp.path());
                    let generation = current.extra["operation_generation"].as_u64().unwrap();
                    current
                        .extra
                        .insert("operation_generation".into(), json!(generation + 1));
                    current.extra.remove("passage_separation");
                    current.message = "A newer operation owns this message.".into();
                    host.state.insert_job(current);
                }
                "unrelated" => {
                    let current = host.job().await;
                    let mut document = current["document"].clone();
                    document["segments"][1]["text"] = json!("my neighbouring correction");
                    document["speakers"]["speaker_0"] = json!("Renamed Ada");
                    let response = host
                        .request(
                            reqwest::Method::PUT,
                            "/transcript",
                            Some(json!({"revision":current["revision"],"document":document})),
                        )
                        .await;
                    assert_eq!(response.status(), 200);
                }
                _ => {}
            }
            replay.release();
        }
        host.state.drain();
        let finished = host.job().await;
        assert_eq!(finished["status"], "ready", "{mode}");
        assert!(finished.get("passage_separation").is_none(), "{mode}");
        if mode == "stale_generation" {
            assert_eq!(finished["message"], "A newer operation owns this message.");
        } else if matches!(mode, "edit" | "cancel" | "failure") {
            assert!(
                finished["separation_error"]
                    .as_str()
                    .is_some_and(|reason| !reason.is_empty()),
                "{mode}"
            );
            assert_eq!(
                finished["message"], SEPARATION_STOPPED,
                "{mode}: the editor status must report that separation stopped"
            );
        }
        assert_eq!(
            replay.calls.load(Ordering::SeqCst),
            usize::from(!skip),
            "{mode}"
        );
        if mode == "unrelated" {
            published(&finished, &PAIR);
            assert_eq!(
                segment(&finished, "adjacent")["text"],
                "my neighbouring correction"
            );
            assert_eq!(finished["document"]["speakers"]["speaker_0"], "Renamed Ada");
        } else {
            let rows = finished["document"]["segments"].as_array().unwrap();
            assert_eq!(rows.len(), 2, "{mode}");
            assert!(rows[0].get("separation_candidate").is_none(), "{mode}");
            assert!(rows[0].get("separation").is_none(), "{mode}");
            if matches!(mode, "empty_voice" | "missing_speech") {
                assert!(finished.get("separation_error").is_none());
                assert!(finished.get("separation_error_segment_id").is_none());
                assert_ne!(finished["message"], SEPARATION_STOPPED);
                assert_ne!(
                    finished["message"], "Original passage kept.",
                    "{mode}: automatic rejection must not clobber the job banner"
                );
            }
            assert_eq!(rows[0]["id"], "mixed", "{mode}");
            assert_eq!(
                rows[0]["text"],
                if mode == "edit" {
                    "my concurrent correction"
                } else {
                    ORIGINAL
                },
                "{mode}"
            );
            assert_eq!(rows[1]["text"], "adjacent words", "{mode}");
            let directory = temp.path().join(JOB).join("separated");
            if directory.exists() {
                assert_eq!(
                    std::fs::read_dir(directory).unwrap().count(),
                    0,
                    "{mode}: rejected automatic work cannot retain generated assets"
                );
            }
        }
        assert!(temp.path().join(JOB).join("audio.wav").is_file());
        host.stop().await;
        if matches!(mode, "cancel" | "failure" | "empty_voice") {
            let state = AppState::open(temp.path()).unwrap();
            let mut previous = stored(temp.path());
            let mut replay = Replay::new(false, false);
            replay.document = previous.document.take();
            let replay = Arc::new(replay);
            state.set_models(replay.clone());
            state.set_issues(Vec::new());
            previous.status = "uploaded".into();
            state.insert_job(previous);
            let host = Host::start(state).await;
            host.post("/run", 202).await;
            host.state.drain();
            assert_eq!(
                replay.calls.load(Ordering::SeqCst),
                0,
                "{mode}: restart cannot repeat the attempted source"
            );
            assert_eq!(
                host.job().await["document"]["segments"][0]["text"],
                ORIGINAL
            );
            host.stop().await;
        }
    }
}

#[tokio::test]
async fn manual_separation_cannot_replace_protected_words_even_with_a_voice_count_override() {
    let temp = tempfile::tempdir().unwrap();
    let state = fixture(temp.path(), false, 2);
    let replay = Arc::new(Replay::new(false, false));
    state.set_models(replay.clone());
    let host = Host::start(state).await;
    let edited = host
        .request(
            reqwest::Method::PATCH,
            "/segments/mixed",
            Some(json!({"segment_revision":2,"changes":{"text":"My reviewed original words."}})),
        )
        .await;
    assert_eq!(edited.status(), 200);
    let before = host.job().await;
    assert!(
        segment(&before, "mixed")["protected_fields"]
            .as_array()
            .unwrap()
            .contains(&json!("text"))
    );
    for request in [
        json!({"revision":before["revision"],"segment_id":"mixed"}),
        json!({"revision":before["revision"],"segment_id":"mixed","voices":3}),
    ] {
        let response = host
            .request(reqwest::Method::POST, "/separation", Some(request))
            .await;
        assert_eq!(response.status(), 409);
    }
    host.state.drain();
    assert_eq!(replay.calls.load(Ordering::SeqCst), 0);
    assert_eq!(host.job().await["document"], before["document"]);
    host.stop().await;
}

#[tokio::test]
async fn automatic_rows_export_restart_restore_and_do_not_repeat_the_same_source() {
    let temp = tempfile::tempdir().unwrap();
    let (state, replay) = automatic_fixture(temp.path(), false, "ordinary");
    let original_audio = std::fs::read(temp.path().join(JOB).join("audio.wav")).unwrap();
    let host = Host::start(state).await;
    host.post("/run", 202).await;
    host.state.drain();
    let split = host.job().await;
    let episode = published(&split, &PAIR);
    let rows = split["document"]["segments"].as_array().unwrap();
    for (channel, row) in rows.iter().enumerate().take(2) {
        assert_eq!(row["separation"]["origin_sample"], 32000);
        assert_eq!(row["separation"]["length_samples"], 32000);
        let asset = temp
            .path()
            .join(JOB)
            .join("separated")
            .join(format!("{episode}-{channel}.wav"));
        let samples = audio::read_pcm16(asset).unwrap();
        assert_eq!(samples, track(channel, 32000));
        let response = host
            .request(
                reqwest::Method::GET,
                &format!("/separation/{episode}/{channel}/audio"),
                None,
            )
            .await;
        assert_eq!(response.status(), 200);
        assert!(response.bytes().await.unwrap().len() > 44);
    }
    host.check_exports(&PAIR).await;
    assert_eq!(replay.calls.load(Ordering::SeqCst), 1);
    host.stop().await;

    let state = AppState::open(temp.path()).unwrap();
    let replay = Arc::new(Replay::new(false, false));
    state.set_models(replay.clone());
    let host = Host::start(state).await;
    assert_eq!(host.job().await["document"], split["document"]);
    let restored = host
        .post(&format!("/separation/{episode}/restore"), 200)
        .await;
    assert_eq!(restored["document"]["segments"][0]["text"], ORIGINAL);
    for _ in 0..2 {
        let current = host.job().await;
        let response = host
            .request(
                reqwest::Method::PUT,
                "/transcript",
                Some(json!({"revision":current["revision"],"document":current["document"]})),
            )
            .await;
        assert_eq!(response.status(), 200);
        let response = host
            .request(reqwest::Method::GET, "/export/json", None)
            .await;
        assert_eq!(response.status(), 200);
    }
    host.state.drain();
    assert_eq!(
        replay.calls.load(Ordering::SeqCst),
        0,
        "GET, save, export and restore cannot start model work"
    );
    host.stop().await;

    let state = AppState::open(temp.path()).unwrap();
    let mut restored_job = stored(temp.path());
    let mut replay = Replay::new(false, false);
    replay.document = restored_job.document.take();
    let replay = Arc::new(replay);
    state.set_models(replay.clone());
    state.set_issues(Vec::new());
    // Re-enter the import Ready boundary with the persisted original source.
    restored_job.status = "uploaded".into();
    state.insert_job(restored_job);
    let host = Host::start(state).await;
    host.post("/run", 202).await;
    host.state.drain();
    let finished = host.job().await;
    assert_eq!(
        replay.calls.load(Ordering::SeqCst),
        0,
        "the persisted attempt must survive restore, saves and restart"
    );
    assert_eq!(
        finished["document"]["segments"].as_array().unwrap().len(),
        2
    );
    assert_eq!(finished["document"]["segments"][0]["text"], ORIGINAL);
    assert_eq!(
        std::fs::read(temp.path().join(JOB).join("audio.wav")).unwrap(),
        original_audio
    );
    host.stop().await;
}

#[tokio::test]
async fn published_rows_get_identity_checks_without_blocking_edits_or_overriding_newer_work() {
    for mode in [
        "match",
        "cancel",
        "stale_generation",
        "child_loss",
        "edit",
        "preference",
        "profile",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let (state, mut replay) = automatic_fixture(temp.path(), true, "ordinary");
        state.set_models(Arc::new(speakerdesk_host::routes::UnavailableModels));
        let replay_mut = Arc::get_mut(&mut replay).unwrap();
        replay_mut.document.as_mut().unwrap().provenance = Some(json!({"kind":"local_inference"}));
        let identity = Arc::new(IdentityReplay {
            entered: AtomicBool::new(false),
            release: (Mutex::new(false), Condvar::new()),
            child_loss: mode == "child_loss",
        });
        replay_mut.identity = Some(identity.clone());
        state.set_models(replay.clone());
        let _release_on_failure = ReleaseOnDrop(replay.clone());
        let mut store = SqliteJobStore::open(temp.path().join("speakerdesk.sqlite")).unwrap();
        let person = store
            .edit_person(|people| {
                let person = people.create_with_id("Lin", 0., "lin").unwrap();
                Ok::<_, speakerdesk_core::error::StoreError>((person.clone(), person))
            })
            .unwrap();
        let profile = voice::VoiceProfile {
            person_id: person.id.clone(),
            version: "v1".into(),
            enrolled_at: 0.,
            model: separated_policy().calibration.model,
            centroid: vec![1., 0., 0.],
            clips: Vec::new(),
            consent: speakerdesk_core::people::EXPLICIT_REMEMBER_VOICE.into(),
        };
        let generation = store.voice_generation(&person.id).unwrap().unwrap();
        assert!(
            store
                .publish_voice(&JobId::parse(JOB).unwrap(), generation, &profile, |_| Ok::<
                    _,
                    speakerdesk_core::error::StoreError,
                >(
                    true
                ))
                .unwrap()
        );
        let profiles_before = store.voice_profiles().unwrap();
        let host = Host::start(state).await;
        host.post("/run", 202).await;
        wait_separation(&replay).await;
        let separating = stored(temp.path());
        replay.release_separation();
        tokio::time::timeout(Duration::from_secs(3), async {
            while !identity.entered.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let split = host.job().await;
        let episode = published(&split, &PAIR);
        let recognizing = stored(temp.path());
        assert_eq!(
            recognizing.extra["operation_generation"],
            separating.extra["operation_generation"]
        );
        assert_eq!(separating.extra["passage_separation"]["id"], episode);
        let checks = recognizing.extra["voice_checks"].as_object().unwrap();
        assert_eq!(checks.len(), 2);
        assert!(
            checks.values().all(
                |check| check["separation_episode"] == episode && check["status"] == "checking"
            )
        );
        match mode {
            "cancel" => {
                host.post("/cancel", 200).await;
            }
            "stale_generation" => {
                let mut job = stored(temp.path());
                job.extra["operation_generation"] =
                    json!(job.extra["operation_generation"].as_u64().unwrap() + 1);
                job.extra.remove("passage_separation");
                job.message = "A newer operation owns this message.".into();
                host.state.insert_job(job);
            }
            "edit" => {
                let row = &split["document"]["segments"][0];
                let response = host.request(reqwest::Method::PATCH,
                    &format!("/segments/{}", row["id"].as_str().unwrap()),
                    Some(json!({"segment_revision":row["machine_revision"],"changes":{"text":"Corrected words."}}))).await;
                assert_eq!(response.status(), 200);
            }
            "preference" => {
                store.set_recognition(false).unwrap();
            }
            "profile" => {
                store.forget_voice("lin").unwrap();
            }
            _ => {}
        }
        replay.release();
        host.state.drain();
        let finished = host.job().await;
        let durable = stored(temp.path());
        assert!(
            durable.extra["voice_checks"]
                .as_object()
                .unwrap()
                .values()
                .all(|check| check["status"] != "checking"),
            "{mode}"
        );
        if mode == "profile" {
            assert!(store.voice_profiles().unwrap().is_empty());
        } else {
            assert_eq!(store.voice_profiles().unwrap(), profiles_before);
        }
        assert_eq!(store.people().unwrap().get("lin").unwrap().name, "Lin");
        if mode == "match" {
            let rows = finished["document"]["segments"].as_array().unwrap();
            assert_eq!(
                finished["document"]["speakers"][rows[0]["speaker"].as_str().unwrap()],
                "Lin"
            );
            assert_eq!(rows[1]["speaker"], "unassigned");
            assert_eq!(
                finished["speaker_assignments"][rows[0]["speaker"].as_str().unwrap()]["person_id"],
                "lin"
            );
            let exported = host
                .request(reqwest::Method::GET, "/export/txt", None)
                .await
                .text()
                .await
                .unwrap();
            assert!(exported.contains("Lin") && exported.contains(PAIR[0]));
            host.stop().await;
            let _reopened = AppState::open(temp.path()).unwrap();
            assert_eq!(stored(temp.path()).document, durable.document);
            assert_eq!(store.voice_profiles().unwrap(), profiles_before);
        } else {
            assert!(
                finished["document"]["segments"][0]["separation"].is_object(),
                "{mode}"
            );
            assert_eq!(
                finished["document"]["segments"][0]["text"],
                if mode == "edit" {
                    "Corrected words."
                } else {
                    PAIR[0]
                },
                "{mode}"
            );
            assert!(
                finished["document"]["segments"].as_array().unwrap()[..2]
                    .iter()
                    .all(|row| row["speaker"] == "unassigned"),
                "{mode}"
            );
            if mode == "stale_generation" {
                assert_eq!(finished["message"], "A newer operation owns this message.");
            }
            let assets = temp.path().join(JOB).join("separated");
            assert_eq!(std::fs::read_dir(assets).unwrap().count(), 2);
            host.stop().await;
            assert_eq!(stored(temp.path()).document, durable.document);
        }
    }
}

#[tokio::test]
async fn manual_separation_restart_edit_retry_and_exports_keep_the_two_audio_clocks() {
    let temp = tempfile::tempdir().unwrap();
    let state = fixture(temp.path(), true, 2);
    state.set_models(Arc::new(Replay::new(false, false)));
    let host = Host::start(state).await;
    let original = host.job().await["document"]["segments"][0].clone();
    host.begin().await;
    host.state.drain();
    let split = host.job().await;
    let episode = published(&split, &PAIR);
    assert_eq!(split["message"], "Separated voices saved.");
    let rows = split["document"]["segments"].as_array().unwrap();
    assert_eq!(rows[0]["separation"]["origin_sample"], 32062);
    assert_eq!(rows[1]["separation"]["length_samples"], 32000);
    let mut forged = split["document"].clone();
    forged["segments"][0]["separation"]["channel"] = json!(1);
    forged["segments"][0]["separation"]["origin_sample"] = json!(0);
    forged["segments"][1]
        .as_object_mut()
        .unwrap()
        .remove("separation");
    forged["segments"].as_array_mut().unwrap()[..2].reverse();
    let response = host
        .request(
            reqwest::Method::PUT,
            "/transcript",
            Some(json!({"revision":split["revision"],"document":forged})),
        )
        .await;
    assert_eq!(
        response.status(),
        200,
        "an unchanged quantized episode remains saveable"
    );
    let saved: Value = response.json().await.unwrap();
    for channel in 0..2 {
        assert_eq!(
            saved["document"]["segments"][channel]["separation"],
            rows[channel]["separation"]
        );
    }
    host.check_exports(&PAIR).await;
    host.stop().await;
    let state = AppState::open(temp.path()).unwrap();
    let replay = Arc::new(Replay::new(false, false));
    state.set_models(replay.clone());
    let host = Host::start(state).await;
    let split = host.job().await;
    assert_eq!(split["document"], saved["document"]);
    let row_id = split["document"]["segments"][0]["id"].as_str().unwrap();
    let sibling = split["document"]["segments"][1].clone();
    let sibling_id = sibling["id"].as_str().unwrap();
    let response = host.request(reqwest::Method::PATCH, &format!("/segments/{row_id}"), Some(json!({"segment_revision":0,"changes":{"text":"my correction","speaker":"speaker_0","start":2.5,"end":3.5}}))).await;
    assert_eq!(response.status(), 200);
    let edited = host.job().await;
    assert_eq!(segment(&edited, sibling_id), &sibling);
    let voice: voice::AudioSegment =
        serde_json::from_value(segment(&edited, row_id).clone()).unwrap();
    assert!(voice::speaker_audio_ranges(&voice, "speaker_0").is_empty());
    assert!(!voice::eligible_segment(&voice, "speaker_0"));
    let response = host
        .request(
            reqwest::Method::POST,
            "/retry",
            Some(json!({"revision":edited["revision"],"segment_id":row_id,"language":"en"})),
        )
        .await;
    assert_eq!(response.status(), 202);
    host.state.drain();
    assert!(replay.retried.load(Ordering::SeqCst));
    let retried = host.job().await;
    assert_eq!(
        segment(&retried, row_id)["retry_candidate"]["text"],
        "retried voice A"
    );
    assert_eq!(segment(&retried, sibling_id), &sibling);
    host.post(&format!("/separation/{episode}/restore"), 409)
        .await;
    let history = host
        .request(
            reqwest::Method::GET,
            &format!("/separation/{episode}/history"),
            None,
        )
        .await
        .error_for_status()
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(history["original"], original);
    assert_eq!(segment(&host.job().await, row_id)["text"], "my correction");
    host.stop().await;
}

#[tokio::test]
async fn edited_cancelled_and_failed_attempts_never_publish_assets_or_replace_words() {
    for mode in ["edit", "cancel", "failure", "second_asset", "empty_voice"] {
        let temp = tempfile::tempdir().unwrap();
        let state = fixture(temp.path(), false, 2);
        let mut replay = Replay::new(true, mode == "failure");
        replay.empty_voice = mode == "empty_voice";
        let replay = Arc::new(replay);
        let _release_on_failure = ReleaseOnDrop(replay.clone());
        state.set_models(replay.clone());
        let host = Host::start(state).await;
        let started = host.begin().await;
        let episode = started["passage_separation"]["id"].as_str().unwrap();
        wait_separation(&replay).await;
        if mode == "edit" {
            let response = host.request(reqwest::Method::PATCH, "/segments/mixed", Some(json!({"segment_revision":2,"changes":{"text":"changed during separation"}}))).await;
            assert_eq!(response.status(), 200);
        } else if mode == "cancel" {
            host.post("/cancel", 200).await;
        } else if mode == "second_asset" {
            // Make the second write fail after the first channel has been saved.
            let directory = temp.path().join(JOB).join("separated");
            std::fs::create_dir_all(directory.join(format!("{episode}-1.part"))).unwrap();
        }
        replay.release();
        host.state.drain();
        let stopped = host.job().await;
        assert_eq!(stopped["status"], "ready");
        assert!(stopped.get("passage_separation").is_none());
        assert_eq!(
            stopped.get("separation_error").is_some(),
            mode != "empty_voice",
            "{mode}"
        );
        assert_eq!(stopped["document"]["segments"].as_array().unwrap().len(), 2);
        assert_eq!(stopped["document"]["segments"][0]["id"], "mixed");
        assert!(!stored(temp.path()).extra.contains_key("separation_history"));
        assert!(
            stopped["document"]["segments"][0]
                .get("separation_candidate")
                .is_none()
        );
        assert_eq!(
            stopped["document"]["segments"][0]["text"],
            if mode == "edit" {
                "changed during separation"
            } else {
                ORIGINAL
            }
        );
        for channel in 0..2 {
            assert!(
                !temp
                    .path()
                    .join(JOB)
                    .join("separated")
                    .join(format!("{episode}-{channel}.wav"))
                    .exists()
            );
        }
        assert!(temp.path().join(JOB).join("audio.wav").is_file());
        host.stop().await;
    }
}

#[tokio::test]
async fn missing_generated_audio_still_allows_restoring_the_original() {
    let temp = tempfile::tempdir().unwrap();
    let state = fixture(temp.path(), false, 2);
    state.set_models(Arc::new(Replay::new(false, false)));
    let host = Host::start(state).await;
    let before = host.job().await;
    host.begin().await;
    host.state.drain();
    let split = host.job().await;
    let episode = published(&split, &PAIR);
    std::fs::remove_file(
        temp.path()
            .join(JOB)
            .join("separated")
            .join(format!("{episode}-1.wav")),
    )
    .unwrap();
    let playback = host
        .request(
            reqwest::Method::GET,
            &format!("/separation/{episode}/1/audio"),
            None,
        )
        .await;
    assert_eq!(playback.status(), 404);
    let original = host
        .request(
            reqwest::Method::GET,
            &format!("/separation/{episode}/original/audio"),
            None,
        )
        .await;
    assert_eq!(original.status(), 200);
    assert_eq!(
        original.bytes().await.unwrap(),
        std::fs::read(temp.path().join(JOB).join("audio.wav")).unwrap()
    );
    let restored = host
        .post(&format!("/separation/{episode}/restore"), 200)
        .await;
    assert_eq!(restored["message"], "Original passage restored.");
    assert_eq!(
        restored["document"]["segments"],
        before["document"]["segments"]
    );
    host.stop().await;
}

#[tokio::test]
async fn restart_stops_only_the_interrupted_attempt_and_keeps_original_audio() {
    let temp = tempfile::tempdir().unwrap();
    let state = fixture(temp.path(), false, 2);
    let initial = Host::start(state.clone()).await;
    let mut stored: Job = serde_json::from_value(initial.job().await).unwrap();
    initial.stop().await;
    stored.message = "Separating overlapping voices. Your original words remain editable.".into();
    stored.extra.insert(
        "passage_separation".into(),
        json!({"id":INTERRUPTED,"segment_id":"mixed"}),
    );
    state.insert_job(stored);
    let directory = temp.path().join(JOB).join("separated");
    std::fs::create_dir_all(&directory).unwrap();
    for filename in [
        format!("{INTERRUPTED}-0.part"),
        format!("{INTERRUPTED}-1.wav"),
        "private-reference.wav".into(),
    ] {
        std::fs::write(directory.join(filename), b"owned attempt data").unwrap();
    }
    let original = std::fs::read(temp.path().join(JOB).join("audio.wav")).unwrap();
    drop(state);
    let host = Host::start(AppState::open(temp.path()).unwrap()).await;
    let job = host.job().await;
    assert_eq!(job["status"], "ready");
    assert_eq!(job["message"], SEPARATION_STOPPED);
    assert!(job.get("passage_separation").is_none());
    assert!(job.get("separation_error").is_some());
    assert!(!directory.join(format!("{INTERRUPTED}-0.part")).exists());
    assert!(!directory.join(format!("{INTERRUPTED}-1.wav")).exists());
    assert!(directory.join("private-reference.wav").is_file());
    assert_eq!(
        std::fs::read(temp.path().join(JOB).join("audio.wav")).unwrap(),
        original
    );
    host.stop().await;
}

#[tokio::test]
async fn three_voices_publish_play_reopen_and_restore_as_one_passage() {
    for (detected, empty_voice) in [(true, false), (false, false), (true, true), (false, true)] {
        let temp = tempfile::tempdir().unwrap();
        let state = fixture(temp.path(), false, 3);
        let mut job = stored(temp.path());
        let doc = job.document.as_mut().unwrap();
        let row = &mut doc.segments[0];
        if detected {
            row.speaker_activity.as_mut().unwrap()["regions"][0]["speakers"] =
                json!(["speaker_0", "speaker_1", "speaker_2"]);
            doc.speakers.insert("speaker_2".into(), "Clay".into());
        } else {
            row.speaker_activity = None;
        }
        let before = serde_json::to_value(&*doc).unwrap();
        let mut models = Replay::new(false, false);
        models.empty_voice = empty_voice;
        if detected {
            models.document = job.document.take();
            job.status = "uploaded".into();
        }
        state.insert_job(job);
        state.set_issues(Vec::new());
        let replay = Arc::new(models);
        state.set_models(replay.clone());
        let host = Host::start(state).await;
        if detected {
            host.post("/run", 202).await;
        } else {
            let current = host.job().await;
            for (count, status) in [(4, 400), (3, 202)] {
                let start=host.request(reqwest::Method::POST,"/separation",Some(json!({"revision":current["revision"],"segment_id":"mixed","voices":count}))).await;
                assert_eq!(start.status(), status);
            }
        }
        host.state.drain();
        let split = host.job().await;
        if empty_voice {
            assert_eq!(replay.calls.load(Ordering::SeqCst), 1);
            assert_eq!(split["document"]["segments"], before["segments"]);
            assert!(split.get("separation_error").is_none());
            assert!(split.get("passage_separation").is_none());
            let directory = temp.path().join(JOB).join("separated");
            assert!(!directory.exists() || std::fs::read_dir(directory).unwrap().next().is_none());
            host.stop().await;
            continue;
        }
        let id = published(&split, &TRIO);
        host.check_exports(&TRIO).await;
        let original = &before["segments"][0];
        for i in 0..=3 {
            let audio = host
                .request(
                    reqwest::Method::GET,
                    &format!("/separation/{id}/{i}/audio"),
                    None,
                )
                .await;
            assert_eq!(audio.status(), if i == 3 { 404 } else { 200 });
        }
        host.stop().await;
        let state = AppState::open(temp.path()).unwrap();
        state.set_models(replay.clone());
        let host = Host::start(state).await;
        assert_eq!(host.job().await["document"], split["document"]);
        let restored = host.post(&format!("/separation/{id}/restore"), 200).await;
        assert_eq!(segment(&restored, "mixed"), original);
        assert_eq!(segment(&restored, "adjacent"), segment(&split, "adjacent"));
        assert_eq!(replay.calls.load(Ordering::SeqCst), 1);
        host.stop().await;
    }
}

#[tokio::test]
async fn automatic_batch_restores_banner_or_keeps_saved_status_while_manual_reports_kept() {
    // 1. Manual rejection sets "Original passage kept." without separation_error.
    let temp = tempfile::tempdir().unwrap();
    let state = fixture(temp.path(), false, 2);
    let mut replay = Replay::new(false, false);
    replay.empty_voice = true;
    state.set_models(Arc::new(replay));
    let host = Host::start(state).await;
    host.begin().await;
    host.state.drain();
    let manual = host.job().await;
    assert_eq!(manual["message"], "Original passage kept.");
    assert!(manual.get("separation_error").is_none());
    let directory = temp.path().join(JOB).join("separated");
    assert!(!directory.exists() || std::fs::read_dir(directory).unwrap().next().is_none());
    host.stop().await;

    // 2. Automatic batch where all passages reject restores pre-batch ready banner.
    let temp = tempfile::tempdir().unwrap();
    let (state, _replay) = automatic_fixture(temp.path(), false, "empty_voice");
    let host = Host::start(state).await;
    host.post("/run", 202).await;
    host.state.drain();
    let auto_rejected = host.job().await;
    assert_eq!(auto_rejected["status"], "ready");
    assert_ne!(auto_rejected["message"], "Original passage kept.");
    assert_ne!(
        auto_rejected["message"],
        "Separating overlapping voices. Your original words remain editable."
    );
    assert!(auto_rejected.get("separation_error").is_none());
    let directory = temp.path().join(JOB).join("separated");
    assert!(!directory.exists() || std::fs::read_dir(directory).unwrap().next().is_none());
    host.stop().await;

    // 3. Automatic batch where passage 1 succeeds and passage 2 rejects keeps "Separated voices saved.".
    struct BatchReplay {
        document: Document,
        calls: AtomicUsize,
    }
    impl ApplicationModels for BatchReplay {
        fn infer(&self, _: &Job, _: &CancellationToken) -> Result<Document, String> {
            Ok(self.document.clone())
        }
        fn separation_available(&self) -> bool {
            true
        }
        fn separate_passage_with_evidence(
            &self,
            pcm: &[f32],
            _: &str,
            _: &CancellationToken,
        ) -> Result<speakerdesk_core::separation::SeparatedVoices, String> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            Ok((
                SeparatedAudio {
                    model: MODEL.into(),
                    channels: std::array::from_fn(|i| track(i, pcm.len())),
                },
                std::array::from_fn(|channel| CandidateVoice {
                    text: if call == 1 && channel == 1 {
                        String::new()
                    } else {
                        PAIR[channel].into()
                    },
                    language: "en".into(),
                    review: false,
                    transcription_review: None,
                }),
                std::array::from_fn(|_| vec![(0, pcm.len())]),
            ))
        }
    }
    let temp = tempfile::tempdir().unwrap();
    let state = AppState::open(temp.path()).unwrap();
    let job: Job = serde_json::from_value(json!({
        "id":JOB,"name":"two-overlaps","status":"uploaded","language":"en","duration":8.,
        "created":0.,"updated":0.,"revision":1
    }))
    .unwrap();
    let doc: Document = serde_json::from_value(json!({
        "speakers":{"speaker_0":"Ada","speaker_1":"Bea","multiple_speakers":"Overlapping speakers"},
        "segments":[{
            "id":"mix1","start":1.,"end":3.,"speaker":"multiple_speakers","text":ORIGINAL,
            "machine_revision":2,"audio_revision":0,
            "speaker_activity":{"audio_revision":0,"observed_end_sample":48000,"regions":[{
                "start_sample":16000,"end_sample":48000,"speakers":["speaker_0","speaker_1"]
            }]}
        },{
            "id":"mix2","start":4.,"end":6.,"speaker":"multiple_speakers","text":ORIGINAL,
            "machine_revision":2,"audio_revision":0,
            "speaker_activity":{"audio_revision":0,"observed_end_sample":96000,"regions":[{
                "start_sample":64000,"end_sample":96000,"speakers":["speaker_0","speaker_1"]
            }]}
        }]
    }))
    .unwrap();
    let folder = temp.path().join(JOB);
    std::fs::create_dir_all(&folder).unwrap();
    let mut writer = audio::RecordingWriter::create(folder.join("audio.wav")).unwrap();
    let mut recording = track(0, 128_000);
    for origin in [16_000usize, 64_000usize] {
        for (i, sample) in recording[origin..origin + 32_000].iter_mut().enumerate() {
            *sample = tone(0, i) + tone(1, i);
        }
    }
    writer.write_samples(&recording).unwrap();
    drop(writer);
    state.insert_job(job);
    state.set_issues(Vec::new());
    let batch_models = Arc::new(BatchReplay {
        document: doc,
        calls: AtomicUsize::new(0),
    });
    state.set_models(batch_models.clone());
    let host = Host::start(state).await;
    host.post("/run", 202).await;
    host.state.drain();
    let finished = host.job().await;
    assert_eq!(batch_models.calls.load(Ordering::SeqCst), 2);
    assert_eq!(finished["message"], "Separated voices saved.");
    assert!(finished.get("separation_error").is_none());
    let rows = finished["document"]["segments"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    assert!(rows[0]["separation"].is_object());
    assert!(rows[1]["separation"].is_object());
    assert_eq!(rows[2]["id"], "mix2");
    assert!(rows[2].get("separation").is_none());
    host.stop().await;
}
