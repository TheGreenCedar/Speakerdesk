#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
//! Native execution test against independently generated synthetic speech references.
//! Run scripts/fetch_linux_runtime.sh target/release/deps/runtime before this test.
//! Set SPEAKERDESK_TEST_LINUX_DEVICE=vulkan+cpu to require the accelerated path.
//! SPEAKERDESK_LINUX_CPU=1 forces the same workload through the CPU backend.
use speakerdesk_core::ipc::{DiarPreset, Request, Response};
use speakerdesk_models::{dispatch::Runtime, operation::Operation};
use std::{path::PathBuf, time::Instant};

#[test]
#[ignore = "requires SPEAKERDESK_TEST_LINUX_MODELS and the private Linux runtime"]
fn native_setup_and_two_speaker_inference() {
    let root = PathBuf::from(std::env::var_os("SPEAKERDESK_TEST_LINUX_MODELS").unwrap());
    let mut runtime = Runtime::new(root).unwrap();
    let mut request = |command| {
        runtime
            .execute(command, &Operation::native().unwrap())
            .unwrap()
    };
    let Response::Ready { device, .. } = request(Request::Hello {
        build_id: String::new(),
    }) else {
        panic!()
    };
    assert_eq!(device, "cpu");
    let mut reader =
        hound::WavReader::new(std::io::Cursor::new(include_bytes!("data/two-voice.wav"))).unwrap();
    let pcm: Vec<_> = reader
        .samples::<i16>()
        .map(|s| f32::from(s.unwrap()) / 32768.)
        .collect();
    for model in [
        "cohere-nano-onnx",
        "silero-speech",
        "nemotron",
        "whisper-language",
        "redimnet2-b6",
        "mossformer2-16k",
        "mossformer2-3spk",
    ] {
        eprintln!("Initializing {model}");
        let Response::Setup(report) = request(Request::SetupCheck {
            models: vec![model.into()],
        }) else {
            panic!()
        };
        assert_eq!(report.len(), 1);
        assert!(report[0].ok);
        eprintln!("{report:?}");
    }
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("data/cohere-reference.json")).unwrap();
    let start = Instant::now();
    let Response::Text(result) = request(Request::Transcribe {
        pcm: pcm.clone(),
        language: "en".into(),
        padding: (0, 0),
    }) else {
        panic!()
    };
    eprintln!("Transcript in {:?}: {result:?}", start.elapsed());
    let Response::Ready { device, .. } = request(Request::Hello {
        build_id: String::new(),
    }) else {
        panic!()
    };
    eprintln!("Resident runtime: {device}");
    if let Ok(required) = std::env::var("SPEAKERDESK_TEST_LINUX_DEVICE") {
        assert_eq!(device, required);
    }
    assert_eq!(result.text, reference["text"]);
    assert_eq!(
        result.token_count as usize,
        reference["tokens"].as_array().unwrap().len()
    );
    let Response::Handle(handle) = request(Request::VadOpen { conditioning: None }) else {
        panic!()
    };
    let Response::Vad(vad) = request(Request::VadFeed {
        handle,
        pcm: pcm.clone(),
        last: true,
    }) else {
        panic!()
    };
    assert_eq!(vad.observed as usize, pcm.len());
    assert!(vad.frames.iter().any(|frame| frame.raw_p > 0.9));
    assert_eq!(request(Request::VadClose { handle }), Response::Ack);
    let Response::Handle(handle) = request(Request::DiarOpen {
        preset: DiarPreset::Offline,
    }) else {
        panic!()
    };
    let Response::Diar(diar) = request(Request::DiarFeed {
        handle,
        pcm: pcm.clone(),
        last: true,
    }) else {
        panic!()
    };
    eprintln!("Turns: {:?}", diar.turns);
    diar.validate(pcm.len() as u64, 0).unwrap();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("data/nemotron-reference.json")).unwrap();
    let turns = reference["turns"].as_array().unwrap();
    assert_eq!(diar.turns.len(), turns.len());
    for (actual, expected) in diar.turns.iter().zip(turns) {
        assert_eq!(actual.speaker, expected["speaker"]);
        assert_eq!(
            actual.start,
            (expected["start"].as_f64().unwrap() * 16000.).round() as u64
        );
        assert_eq!(
            actual.end,
            (expected["end"].as_f64().unwrap() * 16000.).round() as u64
        );
    }
    assert_eq!(request(Request::DiarClose { handle }), Response::Ack);
    let Response::Probe(probe) = request(Request::LanguageProbe { pcm: pcm.clone() }) else {
        panic!()
    };
    let best = probe
        .probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(probe.codes[best], "en");
    // Time the user’s exact edit independently of the decoded spelling.
    let edited = result.text.replace("speaker name", "SpeakerName");
    assert!(edited.contains("SpeakerName"));
    let Response::TimedText(spans) = request(Request::AlignText {
        pcm: pcm.clone(),
        text: edited.clone(),
    }) else {
        panic!("expected supplied-text timing")
    };
    let units = speakerdesk_core::timing::raw_units(
        &edited,
        speakerdesk_core::timing_policy::TIMING_UNIT_POLICY_ID,
    )
    .unwrap();
    assert_eq!(spans.len(), units.len());
    let mut end = 0;
    for (unit, span) in units.iter().zip(spans) {
        assert_eq!(span.utf16, [unit.start_utf16, unit.end_utf16]);
        let [a, b] = span.samples.expect("spoken unit aligned");
        assert!(end <= a && a < b && b <= pcm.len());
        end = b;
    }
    let voice: serde_json::Value =
        serde_json::from_str(include_str!("data/redimnet-mlx-reference.json")).unwrap();
    for (i, crop) in [&pcm[..64000], &pcm[80000..]].into_iter().enumerate() {
        let Response::Embedding(embedding) = request(Request::EmbedVoice { pcm: crop.to_vec() })
        else {
            panic!()
        };
        assert!(embedding.clip.clean);
        let vector = voice["cases"][i]["vector"].as_array().unwrap();
        let cosine: f64 = embedding
            .clip
            .vector
            .iter()
            .zip(vector)
            .map(|(x, y)| x * y.as_f64().unwrap())
            .sum();
        eprintln!("Voice {i} cosine: {cosine}");
        assert!(speakerdesk_core::voice::caller_may_reuse_identity(cosine));
    }
    let mixed: Vec<_> = pcm
        .iter()
        .zip(&pcm[80000..])
        .map(|(a, b)| (a + b) * 0.5)
        .collect();
    let Response::Separated(separated) = request(Request::Separate { pcm: mixed.clone() }) else {
        panic!()
    };
    assert_ne!(separated.channels[0], separated.channels[1]);
    for channel in separated.channels {
        assert_eq!(channel.len(), mixed.len());
        assert!(channel.iter().all(|s| s.is_finite()));
        assert!(channel.iter().any(|s| s.abs() > 0.001));
    }
    let Response::SeparatedThree(trio) = request(Request::SeparateThree { pcm: mixed.clone() })
    else {
        panic!("three-channel request");
    };
    trio.validate(mixed.len()).unwrap();
    let stages = runtime.vulkan_stages();
    eprintln!(
        "Active Vulkan stages [encoder, decoder, tracking, recognition, pairs, trios]: {stages:?}"
    );
    match std::env::var("SPEAKERDESK_TEST_LINUX_DEVICE").as_deref() {
        Ok("vulkan+cpu") => assert_eq!(stages, [true; 6]),
        Ok("cpu") => assert_eq!(stages, [false; 6]),
        _ => {}
    }
}
