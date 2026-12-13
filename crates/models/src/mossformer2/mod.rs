//! Two-source MossFormer2 SS 16 kHz graph from ClearerVoice-Studio
//! `6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61` (Apache-2.0).
//! Three-source 8 kHz graph from alibabasglab/MossFormer2 standalone
//! `5727f739947605f884da8d7a1448c64f32d37b9d` (Apache-2.0).
//! Both run a full window. Core applies a shared playback gain before quantization.
#[cfg(any(windows, target_os = "linux"))]
mod blocks;
#[cfg(target_os = "macos")]
mod layers;
mod manifest;
#[cfg(target_os = "macos")]
pub mod network;
pub mod prepare;
mod three;
#[cfg(any(windows, target_os = "linux"))]
mod weights_gpu;

pub const SOURCE_SHA256: &str = "00a3a48bda492db1e829b85dd443f8f43a43039a3e90f1a24962ea9caf14a11a";
pub const SOURCE_FILE: &str = "last_best_checkpoint.pt";
pub const DERIVED_FILE: &str = "model.safetensors";
pub const DERIVED_SHA256: &str = "f7fc8ec3cdb3200c17c3bf52fa5f836b8d6ec203bd58897f16ffe25e71e74473";

#[cfg(any(windows, target_os = "linux"))]
#[path = "network_windows.rs"]
pub mod network;

// alibabasglab/mossformer2-wsj0mix-3spk (Apache-2.0), 8 kHz.
pub const THREE_SOURCE_SHA256: &str =
    "4828438bc96a5c7f816e32f9389e20c422555d8c0d06d2c871cf744fadd49f47";
pub const THREE_SOURCE_FILE: &str = "pytorch_model.bin";
pub const THREE_DERIVED_FILE: &str = "three.safetensors";
pub const THREE_DERIVED_SHA256: &str =
    "8db41b99237d605b2d6342996cde7d4f9032e212392bc445849340bda611d927";

#[cfg(any(windows, target_os = "linux", test))]
mod portable;
