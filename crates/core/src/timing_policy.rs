//! Frozen identifiers from `alignment_text.py`. The timing agent must not rename them.
pub const PROVIDER_ID: &str = "omnilingual-ctc-mlx-supplied-text-v2";
pub const NORMALIZATION_POLICY_ID: &str = "omni_ctc_attached_ar_marks_ja_separator_v1";
pub const TIMING_UNIT_POLICY_ID: &str = "mixed_script_ctc_character_whitespace_v1";
pub const LEGACY_UNIT_POLICY_ID: &str = "whitespace_runs_v1";
pub const FUNCTIONAL_POLICY_ID: &str = "omni-ctc-mlx-f32-functional-v2-38ff6a225e75";
pub const UPSTREAM_NORMALIZATION_REVISION: &str = "81f51e224ce9e74b02cc2a3eaf21b2d91d743455";
pub const CTC_WEIGHTS_DIR: &str = "mlx-f32-st-v1";

/// Closed score-model identities. Functional timing support is separate from
/// measured timing accuracy; the Windows candidate has no calibrated language.
#[derive(Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub model_sha256: &'static str,
    pub checkpoint: &'static str,
    pub normalization: &'static str,
    pub provider_id: &'static str,
    pub provider_identity_sha256: &'static str,
    pub candidate_runtime: &'static str,
    pub functional_policy_id: &'static str,
    pub accuracy_languages: &'static [&'static str],
}

pub const MAC: Descriptor = Descriptor {
    model_sha256: crate::timing::MODEL,
    checkpoint: crate::alignment::CHECKPOINT,
    normalization: NORMALIZATION_POLICY_ID,
    provider_id: PROVIDER_ID,
    provider_identity_sha256: crate::alignment::NATIVE_PROVIDER,
    candidate_runtime: "rust_mlx_dequantized_float32_GPU",
    functional_policy_id: FUNCTIONAL_POLICY_ID,
    accuracy_languages: &["en"],
};

pub const NANO: Descriptor = Descriptor {
    model_sha256: "fe11567f40ac85715018c0f1cef9c47d864b1dc6c6a3eb1203452d5a6fc381a4",
    checkpoint: "mlx-community/cohere-transcribe-2.0-nano-6bit@bcfe9cf6e6e81ee292267957db51aca8709ed5f6",
    normalization: "nano-nfkc-casefold-tokenizer-v1",
    provider_id: "cohere-transcribe-2-nano-supplied-text-v1",
    provider_identity_sha256: "bb19230db0bc9bc9c02f3f68a372f1ca0efec227bcda64c992a84a8922591d52",
    candidate_runtime: "rust_mlx_cohere_nano_6bit",
    functional_policy_id: "nano-boundary-10ms-v1",
    accuracy_languages: &[],
};

/// The ONNX export carries both acoustic timing heads. Hash all six
/// artifact hashes in filename order plus the runtime, joined with newlines.
/// Keep old timing descriptors readable without accepting them for new audio.
pub const NANO_LINUX: Descriptor = Descriptor {
    model_sha256: "78343484518598f10b6441b9243400c06212f5681eeebac4cfca71570e0205fb",
    checkpoint: "onnx-community/cohere-transcribe-2.0-nano-ONNX@772ddbc4c50b683b944afd58dc48e1bbc9040797",
    provider_id: "cohere-transcribe-2-nano-onnx-supplied-text-v1",
    provider_identity_sha256: "d9ab36aa95ba0166f27f401c4fedc634b115cd9a56cf3a1a4feb21fe82eb47ae",
    candidate_runtime: "rust_ort_1.27.0_nano_q4",
    ..NANO
};
pub const NANO_WINDOWS: Descriptor = Descriptor {
    model_sha256: "86e78a7a17a918cdaf6614c187ec749b730ea305e5e4c4cbd84e84160a1d0e1b",
    provider_identity_sha256: "6041a87b6b71708615dd889bcd6e7ededd945a5c27e5376b1a1477ca373a9aac",
    candidate_runtime: "rust_windowsml_2.4.89_nano_q4",
    ..NANO_LINUX
};

#[cfg(target_os = "linux")]
pub const NATIVE_NANO: &Descriptor = &NANO_LINUX;
#[cfg(windows)]
pub const NATIVE_NANO: &Descriptor = &NANO_WINDOWS;
#[cfg(not(any(windows, target_os = "linux")))]
pub const NATIVE_NANO: &Descriptor = &NANO;

pub const WINDOWS: Descriptor = Descriptor {
    model_sha256: "233ac8980dab9c142ef9fe91ab1d3b5d6309a9549f59a284e50199f7b1081699",
    checkpoint: "omnilingual-ctc-windowsml-f32-v1-233ac8980dab",
    normalization: NORMALIZATION_POLICY_ID,
    provider_id: "omnilingual-ctc-windowsml-supplied-text-v1",
    // SHA-256 of provider/model/runtime/functional-policy strings, newline joined.
    provider_identity_sha256: "b69323bac5488fc9908ff0849629ef91937411633ed3de2cb09932d8e15c93b1",
    candidate_runtime: "rust_windowsml_2.4.89_directml_float32",
    functional_policy_id: "omni-ctc-windowsml-f32-functional-v1-233ac8980dab",
    accuracy_languages: &[],
};

/// Linux runs the same graph on CPU. Score identities include the runtime so
/// persisted Windows timing cannot be attributed to a Linux inference session.
/// SHA-256 of the ONNX graph digest and runtime identifier, newline joined.
pub const LINUX: Descriptor = Descriptor {
    model_sha256: "99b652e42e5787ffb746e57ff045dea45a1f52dcc8289a5232d50705145942a6",
    checkpoint: "omnilingual-ctc-linux-ort-f32-v1-99b652e42e57",
    normalization: NORMALIZATION_POLICY_ID,
    provider_id: "omnilingual-ctc-linux-ort-supplied-text-v1",
    provider_identity_sha256: "3c5b5307f598f5ce00b20883de0b77123cd3e17247e369a702cca5a3329828fe",
    candidate_runtime: "rust_ort_1.27.0_cpu_float32",
    functional_policy_id: "omni-ctc-linux-ort-f32-functional-v1-99b652e42e57",
    accuracy_languages: &[],
};

pub fn descriptor_for_model(model: &str) -> Option<&'static Descriptor> {
    [&NANO, &NANO_LINUX, &NANO_WINDOWS, &MAC, &WINDOWS, &LINUX]
        .into_iter()
        .find(|descriptor| descriptor.model_sha256 == model)
}

impl Descriptor {
    pub fn calibration_for_language(&self, language: &str) -> &'static str {
        if self.accuracy_languages.contains(&language) {
            crate::timing::CALIBRATION
        } else {
            self.functional_policy_id
        }
    }

    pub(crate) fn accepts_calibration(&self, calibration: &str) -> bool {
        calibration == self.functional_policy_id
            || (self.model_sha256 == MAC.model_sha256 && calibration == crate::timing::CALIBRATION)
    }
}
