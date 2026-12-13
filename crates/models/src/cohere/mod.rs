//! Transcribe 2 Nano. Both backends share the prompt and supplied-text timing.
use speakerdesk_core::error::ChildError;
use speakerdesk_core::ipc::AsrText;

mod greedy;
mod preemphasis;

// The earlier MLX graph remains a reproducible, test-only comparison.
#[cfg(all(target_os = "macos", test))]
mod decoder;
#[cfg(all(target_os = "macos", test))]
mod encoder;
#[cfg(target_os = "macos")]
mod features;
#[cfg(target_os = "macos")]
mod layers;
#[cfg(all(target_os = "macos", test))]
mod march;
#[cfg(target_os = "macos")]
pub mod network;

pub use greedy::EOS_TOKEN_ID;
pub use preemphasis::PREEMPHASIS;

#[cfg(target_os = "macos")]
pub const MODEL_ID: &str = "cohere-nano";
#[cfg(any(windows, target_os = "linux"))]
pub const MODEL_ID: &str = "cohere-nano-onnx";

pub const WEIGHT_PIN: &str = speakerdesk_core::timing_policy::NATIVE_NANO.checkpoint;

#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
fn prompt(tokenizer: &tokenizers::Tokenizer, language: &str) -> Option<Vec<u32>> {
    let lang = if language == speakerdesk_core::languages::AUTOMATIC {
        "unklang"
    } else {
        language
    };
    [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|verbatim|>",
        &format!("<|{lang}|>"),
    ]
    .iter()
    .map(|token| tokenizer.token_to_id(token))
    .collect()
}

pub fn transcribe(
    _pcm: &[f32],
    _language: &str,
    _padding: (u32, u32),
) -> Result<AsrText, ChildError> {
    Err(ChildError::Unimplemented)
}

#[cfg(any(windows, target_os = "linux"))]
#[path = "network_windows.rs"]
pub mod network;

#[cfg(any(windows, target_os = "linux"))]
#[path = "features_windows.rs"]
mod features;
