//! Native installation conversion. Candle interprets the pinned PyTorch container;
//! the input dictionary is read as data without executing Python code.
#[cfg(not(target_os = "macos"))]
use crate::onnx_runtime::error;
#[cfg(target_os = "macos")]
use crate::weights::{error, verify};
#[cfg(target_os = "macos")]
use candle_core::pickle::PthTensors;
use candle_core::{
    DType,
    pickle::{Object, Stack},
};
use safetensors::tensor::TensorView;
use sha2::{Digest, Sha256};
use speakerdesk_core::error::ChildError;
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

#[cfg(target_os = "macos")]
pub fn convert(directory: &Path, destination: &Path) -> Result<(), ChildError> {
    convert_cancellable(directory, destination, &AtomicBool::new(false))
}

#[cfg(target_os = "macos")]
pub fn convert_cancellable(
    directory: &Path,
    destination: &Path,
    cancel: &AtomicBool,
) -> Result<(), ChildError> {
    if cancel.load(Ordering::Acquire) {
        return Err(ChildError::Cancelled);
    }
    verify(directory, &[(super::SOURCE_FILE, super::SOURCE_SHA256)])?;
    let parameters = super::manifest::parameters().map_err(error)?;
    let source =
        PthTensors::new(directory.join(super::SOURCE_FILE), Some("model")).map_err(error)?;
    if source.tensor_infos().len() != parameters.len() {
        return Err(error("unexpected MossFormer2 checkpoint inventory"));
    }
    let mut tensors = Vec::with_capacity(parameters.len());
    for parameter in parameters {
        if cancel.load(Ordering::Acquire) {
            return Err(ChildError::Cancelled);
        }
        let tensor = source
            .get(&parameter.name)
            .map_err(error)?
            .ok_or_else(|| error(format!("missing MossFormer2 tensor {}", parameter.name)))?;
        if tensor.dtype() != DType::F32 || tensor.dims() != parameter.shape {
            return Err(error(format!(
                "invalid MossFormer2 tensor {}",
                parameter.name
            )));
        }
        let data = tensor
            .flatten_all()
            .map_err(error)?
            .to_vec1::<f32>()
            .map_err(error)?;
        if data.iter().any(|x| !x.is_finite()) {
            return Err(error(format!(
                "nonfinite MossFormer2 tensor {}",
                parameter.name
            )));
        }
        let bytes: Vec<u8> = data.into_iter().flat_map(f32::to_le_bytes).collect();
        if format!("{:x}", Sha256::digest(&bytes)) != parameter.sha256 {
            return Err(error(format!(
                "MossFormer2 tensor digest differs: {}",
                parameter.name
            )));
        }
        tensors.push((parameter.name, parameter.shape, bytes));
    }
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes).map(|view| (name, view))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(error)?;
    if cancel.load(Ordering::Acquire) {
        return Err(ChildError::Cancelled);
    }
    safetensors::tensor::serialize_to_file(views, None, destination).map_err(error)
}

/// Read the verified bytes once. Reopening a path for each of the 1,099 tensors
/// would allow the file to change after verification.
pub fn convert_three_cancellable(
    directory: &Path,
    destination: &Path,
    cancel: &AtomicBool,
) -> Result<(), ChildError> {
    use std::io::{BufReader, Cursor};
    if cancel.load(Ordering::Acquire) {
        return Err(ChildError::Cancelled);
    }
    let bytes = std::fs::read(directory.join(super::THREE_SOURCE_FILE)).map_err(error)?;
    if format!("{:x}", Sha256::digest(&bytes)) != super::THREE_SOURCE_SHA256 {
        return Err(error("unexpected three-speaker MossFormer2 checkpoint"));
    }
    let mut archive = zip::ZipArchive::new(Cursor::new(&bytes)).map_err(error)?;
    let mut stack = Stack::empty();
    stack
        .read_loop(&mut BufReader::new(
            archive.by_name("pytorch_model/data.pkl").map_err(error)?,
        ))
        .map_err(error)?;
    let Object::Dict(entries) = stack.finalize().map_err(error)? else {
        return Err(error("invalid MossFormer2 state dictionary"));
    };
    let mut expected = super::manifest::parameters()
        .map_err(error)?
        .into_iter()
        .map(|p| (p.name, p.shape))
        .collect::<std::collections::HashMap<_, _>>();
    let mut views = Vec::with_capacity(expected.len());
    for (key, value) in entries {
        if cancel.load(Ordering::Acquire) {
            return Err(ChildError::Cancelled);
        }
        if matches!(&key, Object::Unicode(k) if k == "_metadata") {
            continue;
        }
        let info = value
            .into_tensor_info(key, Path::new("pytorch_model/data"))
            .map_err(error)?
            .ok_or_else(|| error("invalid MossFormer2 tensor entry"))?;
        // The two graphs share every tensor shape except the speaker projection.
        let name = match info.name.as_str() {
            "decoder.weight" => "dec.weight".to_owned(),
            "encoder.conv1d.weight" => "enc.conv1d.weight".to_owned(),
            _ => info
                .name
                .replace("masknet.dual_mdl.0.", "mask_net.mdl.")
                .replace("masknet.", "mask_net.")
                .replace("intra_mdl.mdl.flashT.", "intra_mdl.mossformerM.")
                .replace("intra_mdl.mdl.norm.norm.", "intra_mdl.norm."),
        };
        let mut shape = expected
            .remove(&name)
            .ok_or_else(|| error(format!("unexpected MossFormer2 tensor {name}")))?;
        if name.starts_with("mask_net.conv1d_out.") {
            shape[0] = 3 * 512;
        }
        let storage = archive.by_name(&info.path).map_err(error)?;
        let offset = storage
            .data_start()
            .ok_or_else(|| error("missing MossFormer2 storage"))? as usize;
        let size = shape.iter().product::<usize>() * 4;
        if info.dtype != DType::F32
            || info.layout.dims() != shape
            || !info.layout.is_contiguous()
            || info.layout.start_offset() != 0
            || storage.compression() != zip::CompressionMethod::Stored
            || storage.size() as usize != size
        {
            return Err(error(format!(
                "invalid MossFormer2 layout {name}: {:?}",
                info.layout
            )));
        }
        let data = bytes
            .get(offset..offset + size)
            .ok_or_else(|| error("truncated MossFormer2 storage"))?;
        let view = TensorView::new(safetensors::Dtype::F32, shape, data).map_err(error)?;
        views.push((name, view));
    }
    if !expected.is_empty() {
        return Err(error("incomplete three-speaker MossFormer2 checkpoint"));
    }
    let prepared = safetensors::tensor::serialize(views, None).map_err(error)?;
    if format!("{:x}", Sha256::digest(&prepared)) != super::THREE_DERIVED_SHA256 {
        return Err(error("unexpected three-speaker MossFormer2 conversion"));
    }
    if cancel.load(Ordering::Acquire) {
        return Err(ChildError::Cancelled);
    }
    use std::io::Write;
    let mut file = std::fs::File::create_new(destination).map_err(error)?;
    file.write_all(&prepared).map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires the frozen 670 MB checkpoint; no inference"]
    fn native_conversion_preserves_all_pinned_tensor_bytes_and_rejects_corruption() {
        let directory =
            std::env::var_os("SPEAKERDESK_MOSSFORMER_CHECKPOINT").expect("checkpoint directory");
        let temporary = tempfile::tempdir().unwrap();
        let destination = temporary.path().join(super::super::DERIVED_FILE);
        convert(Path::new(&directory), &destination).unwrap();
        let mut bytes = std::fs::read(destination).unwrap();
        super::super::manifest::validate(&bytes).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        assert!(super::super::manifest::validate(&bytes).is_err());
        assert!(matches!(
            convert_cancellable(
                Path::new(&directory),
                &temporary.path().join("cancelled"),
                &AtomicBool::new(true)
            ),
            Err(ChildError::Cancelled)
        ));
        assert!(!temporary.path().join("cancelled").exists());
    }

    #[test]
    fn three_speaker_conversion_rejects_cancellation_and_wrong_sources_before_writing() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join(super::super::THREE_DERIVED_FILE);
        let convert =
            |stop| convert_three_cancellable(root.path(), &output, &AtomicBool::new(stop));
        assert!(matches!(convert(true), Err(ChildError::Cancelled)));
        std::fs::write(
            root.path().join(super::super::THREE_SOURCE_FILE),
            b"not a checkpoint",
        )
        .unwrap();
        assert!(matches!(convert(false), Err(ChildError::Failed { .. })));
        assert!(!output.exists());
    }
}
