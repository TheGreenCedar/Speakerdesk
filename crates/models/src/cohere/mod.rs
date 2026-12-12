//! Mac runs Transcribe 2 Nano. Windows keeps its qualified March ONNX graphs.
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
pub const MODEL_ID: &str = "cohere-speech";

#[cfg(target_os = "macos")]
pub const WEIGHT_PIN: &str = speakerdesk_core::timing_policy::NANO.checkpoint;
#[cfg(not(target_os = "macos"))]
pub const WEIGHT_PIN: &str =
    "spokedotso/cohere-transcribe-03-2026-mlx-4bit@064e51eab6db47066cbeaa85e2894b5691bd8d12";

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
