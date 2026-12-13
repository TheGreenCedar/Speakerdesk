//! Normalize the two admitted checkpoint layouts to the same row-major FLASH
//! and FSMN parameter banks. No file name is read from a graph.
use candle_core::Tensor;
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::path::Path;

pub(super) type Tensors = HashMap<String, Vec<f32>>;

pub(super) fn three(weights: &HashMap<String, Tensor>, phase: usize) -> Option<Tensors> {
    let layer = if phase.is_multiple_of(2) {
        "layers"
    } else {
        "fsmn"
    };
    let prefix = format!("mask_net.mdl.intra_mdl.mossformerM.{layer}.{}.", phase / 2);
    let mut map = Tensors::new();
    for (key, t) in weights {
        let Some(name) = key.strip_prefix(&prefix) else {
            continue;
        };
        let t = if t.rank() == 2 && name.ends_with(".weight") {
            t.t().ok()?.contiguous().ok()?
        } else {
            t.clone()
        };
        map.insert(name.into(), t.flatten_all().ok()?.to_vec1().ok()?);
    }
    Some(map)
}

// ONNX's constant folding transposes linear weights, and renames the
// resulting constants in the fixed exports (verified on admission).
#[cfg(target_os = "linux")]
pub(super) fn pair(directory: &Path, phase: usize, data: &[u8]) -> Option<Tensors> {
    let name = if phase.is_multiple_of(2) {
        "flash"
    } else {
        "fsmn"
    };
    let bytes = std::fs::read(directory.join(format!("{name}-{:02}.onnx", phase / 2))).ok()?;
    let graph = onnx_rs::parse(&bytes).ok()?.graph?;
    let mut map = Tensors::new();
    for t in graph.initializer {
        let key = t.name().strip_prefix("block.").unwrap_or(t.name());
        let name = match key {
            "onnx::MatMul_1290" => "to_hidden.mdl.1.weight",
            "onnx::MatMul_1291" => "to_qk.mdl.1.weight",
            "onnx::MatMul_1414" => "to_out.mdl.1.weight",
            "onnx::PRelu_136" => "conv1.1.weight",
            "onnx::MatMul_137" => "gated_fsmn.to_u.mdl.1.weight",
            "onnx::MatMul_138" => "gated_fsmn.to_v.mdl.1.weight",
            "onnx::MatMul_139" => "gated_fsmn.fsmn.linear.weight",
            "onnx::MatMul_140" => "gated_fsmn.fsmn.project.weight",
            "onnx::PRelu_146" => "gated_fsmn.fsmn.conv.prelu1.weight",
            "onnx::PRelu_152" => "gated_fsmn.fsmn.conv.prelu2.weight",
            s if s.starts_with("speakerdesk_attention") => continue,
            s => s,
        };
        let x = if t.external_data().is_empty() {
            t.as_f32()?.into_owned()
        } else {
            let field = |s| {
                t.external_data()
                    .iter()
                    .find(|f| f.key == s)?
                    .value
                    .parse::<usize>()
                    .ok()
            };
            let start = field("offset")?;
            let range = start..start.checked_add(field("length")?)?;
            bytemuck::try_cast_slice::<_, f32>(data.get(range)?)
                .ok()?
                .to_vec()
        };
        map.insert(name.to_owned(), x);
    }
    Some(map)
}

pub(super) struct Packed {
    pub offsets: HashMap<String, u32>,
    pub data: Vec<f32>,
}
impl Packed {
    pub fn new(tensors: Tensors) -> Option<Self> {
        let mut data = Vec::new();
        let mut offsets = HashMap::new();
        for (key, values) in tensors {
            offsets.insert(key.clone(), u32::try_from(data.len() / 4).ok()?);
            if values.len() == 1 {
                data.extend([values[0]; 4]);
            } else if key == "conv1.0.weight" || key == "conv2.weight" {
                let width = if key == "conv1.0.weight" { 512 } else { 256 };
                // A kernel-1 convolution is also just a linear projection.
                for i in 0..width {
                    data.extend(values.iter().skip(i).step_by(width));
                }
            } else if key.contains(".sequential.1.conv.weight") || key.contains(".conv.conv") {
                // Grouped dilated convolutions use one channel or two per group.
                let width = if key.ends_with(".conv.conv2.weight") {
                    2
                } else {
                    1
                };
                let taps = if key.contains(".conv.conv") { 39 } else { 17 };
                for channel in 0..width {
                    for k in 0..taps {
                        data.extend(values.iter().skip(channel * taps + k).step_by(width * taps));
                    }
                }
            } else {
                data.extend(values);
            }
            if !data.len().is_multiple_of(4) {
                return None;
            }
        }
        Some(Self { offsets, data })
    }
}
