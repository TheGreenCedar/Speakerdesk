use super::{super::march, Network};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};

fn read_pcm(dir: &Path, id: &str) -> Vec<f32> {
    assert!(
        id.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    );
    let mut wav = hound::WavReader::open(dir.join(format!("{id}.wav"))).unwrap();
    let spec = wav.spec();
    assert_eq!(
        (spec.channels, spec.sample_rate, spec.bits_per_sample),
        (1, 16000, 16)
    );
    wav.samples::<i16>()
        .map(|v| f32::from(v.unwrap()) / 32768.)
        .collect()
}

#[test]
#[ignore = "requires local trial weights and a public or synthetic 16 kHz clip manifest"]
fn replay_crops() {
    let variant = env::var("TRIAL_MODEL").unwrap();
    let weights = PathBuf::from(env::var_os("TRIAL_WEIGHTS").unwrap());
    let dir = PathBuf::from(env::var_os("TRIAL_CLIPS").unwrap());
    let auto = env::var_os("TRIAL_AUTO").is_some();
    let manifest: Value =
        serde_json::from_slice(&fs::read(dir.join("clips.json")).unwrap()).unwrap();
    let cancel = AtomicBool::new(false);
    let start = Instant::now();
    crate::metallib::prepare(None).unwrap();
    let mut march = None;
    let mut v2 = None;
    if variant == "march" {
        assert!(
            !auto,
            "March requires the product's separate language detector"
        );
        march = Some(march::Network::load(&weights).unwrap());
    } else {
        v2 = Some(Network::load_variant(&weights, &variant).unwrap());
    }
    let load_ms = start.elapsed().as_millis();
    let mut rows = Vec::new();
    for (id, clip) in manifest.as_object().unwrap() {
        let pcm = read_pcm(&dir, id);
        let lang = if auto {
            "auto"
        } else {
            clip["lang"].as_str().unwrap()
        };
        let start = Instant::now();
        let asr = match &mut march {
            Some(model) => model.transcribe(&pcm, lang, (0, 0), &cancel),
            None => v2.as_ref().unwrap().transcribe(&pcm, lang, (0, 0), &cancel),
        }
        .unwrap();
        let ms = start.elapsed().as_secs_f64() * 1000.;
        assert!(asr.token_count < 448, "truncated output in {id}");
        assert!(
            !asr.text.contains('\u{fffd}'),
            "incomplete character in {id}"
        );
        let mut row = json!({"id":id,"lang":lang,"text":asr.text,"tokens":asr.token_count,"ms":ms,"samples":pcm.len()});
        if let Some(model) = &v2 {
            let start = Instant::now();
            let spans = model.align(&pcm, &asr.text, &cancel).unwrap();
            row["timing_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
            let mut cursor = 0;
            let mut end = 0;
            let original: Vec<_> = asr.text.encode_utf16().collect();
            for span in &spans {
                let [a, b] = span.utf16;
                assert!(a >= cursor && b > a && b <= original.len());
                assert!(
                    String::from_utf16(&original[cursor..a])
                        .unwrap()
                        .trim()
                        .is_empty()
                );
                let unit = String::from_utf16(&original[a..b]).unwrap();
                if let Some([from, to]) = span.samples {
                    assert!(end <= from && from < to && to <= pcm.len());
                    end = to;
                } else {
                    assert!(
                        !unit.chars().any(char::is_alphanumeric),
                        "untimed {unit} in {id}"
                    );
                }
                cursor = b;
            }
            assert!(
                String::from_utf16(&original[cursor..])
                    .unwrap()
                    .trim()
                    .is_empty()
            );
            row["timing"] = json!(spans);
        }
        rows.push(row);
    }
    assert!(!rows.is_empty());
    println!(
        "{}",
        json!({"load_ms":load_ms,"mlx_peak_bytes":mlx_rs::memory::peak_memory().unwrap(),"rows":rows})
    );
}

#[test]
#[ignore = "requires local trial weights and a public or synthetic Japanese or Mandarin clip"]
fn child_protocol() {
    use crate::{
        operation::Operation,
        serve::{read_envelope, serve_with, write_envelope},
    };
    use speakerdesk_core::ipc::{Envelope, EnvelopeBody, Request, Response};
    use std::os::unix::net::UnixStream;
    let variant = env::var("TRIAL_MODEL").unwrap();
    let weights = PathBuf::from(env::var_os("TRIAL_WEIGHTS").unwrap());
    let dir = PathBuf::from(env::var_os("TRIAL_CLIPS").unwrap());
    let manifest: Value =
        serde_json::from_slice(&fs::read(dir.join("clips.json")).unwrap()).unwrap();
    let (id, clip) = manifest
        .as_object()
        .unwrap()
        .iter()
        .find(|(_, c)| matches!(c["lang"].as_str(), Some("ja" | "zh")))
        .unwrap();
    let pcm = read_pcm(&dir, id);
    let language = clip["lang"].as_str().unwrap().to_owned();
    assert_eq!(variant, "nano");
    let root = tempfile::tempdir().unwrap();
    std::os::unix::fs::symlink(weights, root.path().join("cohere-nano")).unwrap();
    let mut runtime = crate::dispatch::Runtime::new(root.path().to_owned()).unwrap();
    // Old Mac models in the same installation must not satisfy the new contract.
    for request in [
        Request::SetupCheck {
            models: vec!["cohere-speech".into()],
        },
        Request::SetupCheck {
            models: vec!["coarse-alignment".into()],
        },
        Request::PrepareAlignment,
        Request::CtcScores {
            pcm: pcm.clone(),
            token_ids: vec![0],
        },
    ] {
        assert_eq!(
            runtime.execute(request, &Operation::native().unwrap()),
            Err(speakerdesk_core::error::ChildError::Unimplemented)
        );
    }
    let (mut client, server) = UnixStream::pair().unwrap();
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(60)))
        .unwrap();
    let host = std::thread::spawn(move || {
        let mut id = 0;
        let mut call = |request| {
            id += 1;
            write_envelope(
                &mut client,
                Envelope {
                    request_id: id,
                    body: EnvelopeBody::Request(request),
                },
            )
            .unwrap();
            let reply = read_envelope(&mut client).unwrap();
            assert_eq!(reply.request_id, id);
            let EnvelopeBody::Response(Ok(value)) = reply.body else {
                panic!("unexpected reply: {reply:?}")
            };
            value
        };
        let Response::Setup(loaded) = call(Request::SetupCheck {
            models: vec!["cohere-nano".into()],
        }) else {
            panic!("expected setup")
        };
        assert_eq!(loaded[0].model, crate::cohere::WEIGHT_PIN);
        let Response::Handle(handle) = call(Request::TranscribeOpen {
            pcm: pcm.clone(),
            language: language.clone(),
            padding: (3200, 3200),
        }) else {
            panic!("expected session")
        };
        assert_eq!(
            call(Request::TranscribeStep { handle }),
            Response::TranscriptionProgress(None)
        );
        let Response::Text(text) = call(Request::Transcribe {
            pcm: pcm.clone(),
            language,
            padding: (3200, 3200),
        }) else {
            panic!("expected text")
        };
        assert!(
            text.text
                .chars()
                .any(speakerdesk_core::timing::cjk_character)
        );
        assert!(!text.text.contains('\u{fffd}'));
        let edited = format!("「{}」", text.text);
        let Response::TimedText(units) = call(Request::AlignText {
            pcm,
            text: edited.clone(),
        }) else {
            panic!("expected timing")
        };
        assert_eq!(
            units.last().unwrap().utf16[1],
            edited.encode_utf16().count()
        );
        assert!(units.iter().any(|u| u.samples.is_some()));
        let mut finished = None;
        for _ in 0..448 {
            let Response::TranscriptionProgress(reply) = call(Request::TranscribeStep { handle })
            else {
                panic!("expected progress")
            };
            if reply.is_some() {
                finished = reply;
                break;
            }
        }
        assert_eq!(finished, Some(text));
        assert_eq!(call(Request::TranscribeClose { handle }), Response::Ack);
        assert_eq!(call(Request::Shutdown), Response::Ack);
    });
    serve_with(
        server.try_clone().unwrap(),
        server,
        |request, op| runtime.execute(request, op),
        Operation::native,
    )
    .unwrap();
    host.join().unwrap();
}
