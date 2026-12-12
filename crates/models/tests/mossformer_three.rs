//! Opt-in test on independent, time-aligned clean sources and their sum.
use speakerdesk_models::mossformer2::{
    THREE_DERIVED_FILE, network::ThreeNetwork, prepare::convert_three_cancellable,
};
use std::{path::Path, sync::atomic::AtomicBool};

fn read(path: &Path) -> Vec<f32> {
    let mut audio = hound::WavReader::open(path).unwrap();
    assert_eq!(audio.spec().sample_rate, 16_000);
    assert_eq!(audio.spec().channels, 1);
    audio
        .samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.)
        .collect()
}

fn correlation(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>()
    };
    dot(a, b).abs() / (dot(a, a) * dot(b, b)).sqrt()
}

#[test]
#[ignore = "needs SPEAKERDESK_THREE_FIXTURES containing model/pytorch_model.bin and trial, holdout WAVs"]
fn three_distinct_estimates_each_improve_on_the_same_mixture() {
    let root = std::path::PathBuf::from(std::env::var_os("SPEAKERDESK_THREE_FIXTURES").unwrap());
    let converted = tempfile::tempdir().unwrap();
    let cancel = AtomicBool::new(false);
    let target = converted.path().join(THREE_DERIVED_FILE);
    convert_three_cancellable(&root.join("model"), &target, &cancel).unwrap();
    let mut network = ThreeNetwork::load_three(converted.path()).unwrap();
    for case in ["trial", "holdout"] {
        let folder = root.join(case);
        let mix = read(&folder.join("mix.wav"));
        let outputs = network.separate_three(&mix, &cancel).unwrap();
        let mut used = [false; 3];
        for name in ["a.wav", "b.wav", "c.wav"] {
            let source = read(&folder.join(name));
            let before = correlation(&mix, &source);
            let scores = outputs.each_ref().map(|out| correlation(out, &source));
            eprintln!("{case} {name} mixture={before:.4} separated={scores:.4?}");
            let (best, score) = scores
                .into_iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert!(scores.iter().all(|v| v.is_finite()));
            assert!(!used[best], "{case} {name} reused channel {best}");
            assert!(score > before, "{case} {name} did not improve");
            used[best] = true;
        }
    }
    drop(network);
    std::fs::write(target, b"corrupt").unwrap();
    assert!(ThreeNetwork::load_three(converted.path()).is_err());
}
