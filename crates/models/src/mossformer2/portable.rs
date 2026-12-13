//! Portable forward for the three-speaker checkpoint. Windows and Linux have no
//! three-output ONNX stages. The pair's 50 admitted graphs stay unchanged.
//! Matrices are time-major [frames, channels], batch size one throughout.
use candle_core::{Device, Result as TensorResult, Tensor};
use sha2::{Digest, Sha256};
use speakerdesk_core::error::ChildError;
use std::{
    collections::HashMap,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

const GROUP: usize = 256;
const BASE: &str = "mask_net.mdl.intra_mdl.mossformerM";

pub struct ThreeNetwork {
    weights: HashMap<String, Tensor>,
    #[cfg(any(windows, target_os = "linux"))]
    gpu: Option<super::blocks::Blocks>,
}

fn error(cause: impl std::fmt::Display) -> ChildError {
    ChildError::failed(format!("MossFormer2: {cause}"), false)
}

fn check(cancel: &AtomicBool) -> Result<(), ChildError> {
    if cancel.load(Ordering::Acquire) {
        Err(ChildError::Cancelled)
    } else {
        Ok(())
    }
}

impl ThreeNetwork {
    #[cfg(any(windows, target_os = "linux"))]
    pub(crate) fn uses_vulkan(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn load_three(directory: &Path) -> Result<Self, ChildError> {
        let bytes = std::fs::read(directory.join(super::THREE_DERIVED_FILE)).map_err(error)?;
        if format!("{:x}", Sha256::digest(&bytes)) != super::THREE_DERIVED_SHA256 {
            return Err(error("invalid three-speaker weights"));
        }
        let weights = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu).map_err(error)?;
        Ok(Self {
            #[cfg(any(windows, target_os = "linux"))]
            gpu: super::blocks::Blocks::three(&weights),
            weights,
        })
    }

    pub fn separate_three(
        &mut self,
        pcm: &[f32],
        cancel: &AtomicBool,
    ) -> Result<[Vec<f32>; 3], ChildError> {
        super::three::separate(pcm, cancel, |input| {
            let (encoded, residual) = self.encode(input).map_err(error)?;
            #[cfg(any(windows, target_os = "linux"))]
            if let Some(blocks) = &mut self.gpu {
                let (frames, width) = residual.dims2().map_err(error)?;
                let mut state = Some(
                    residual
                        .flatten_all()
                        .and_then(|t| t.to_vec1::<f32>())
                        .map_err(error)?,
                );
                for step in 0..48 {
                    check(cancel)?;
                    state = state.and_then(|x| blocks.run(step, &x));
                    if state.is_none() {
                        break;
                    }
                }
                if let Some(x) = state {
                    check(cancel)?;
                    let x = Tensor::from_vec(x, (frames, width), &Device::Cpu).map_err(error)?;
                    return self
                        .decode(x, residual, encoded, input.len())
                        .map_err(error);
                }
                self.gpu = None;
                eprintln!("Retrying three-voice separation on CPU");
            }
            let mut x = residual.clone();
            for i in 0..24 {
                check(cancel)?;
                x = self
                    .flash(&x, &format!("{BASE}.layers.{i}"))
                    .map_err(error)?;
                check(cancel)?;
                x = self.fsmn(&x, &format!("{BASE}.fsmn.{i}")).map_err(error)?;
            }
            check(cancel)?;
            self.decode(x, residual, encoded, input.len())
                .map_err(error)
        })
    }

    fn weight(&self, name: &str) -> TensorResult<&Tensor> {
        self.weights
            .get(name)
            .ok_or_else(|| candle_core::Error::Msg(format!("missing tensor {name}")))
    }

    // Dense linear and stride-1, kernel-1 convolutions are the same operation.
    fn linear(&self, x: &Tensor, name: &str) -> TensorResult<Tensor> {
        let weight = self.weight(&format!("{name}.weight"))?.flatten_from(1)?;
        let y = x.matmul(&weight.t()?)?;
        match self.weights.get(&format!("{name}.bias")) {
            Some(bias) => y.broadcast_add(bias),
            None => Ok(y),
        }
    }

    fn norm(&self, x: &Tensor, name: &str, axes: &[usize], eps: f64) -> TensorResult<Tensor> {
        let centered = x.broadcast_sub(&x.mean_keepdim(axes)?)?;
        let std = (centered.sqr()?.mean_keepdim(axes)? + eps)?.sqrt()?;
        centered
            .broadcast_div(&std)?
            .broadcast_mul(self.weight(&format!("{name}.weight"))?)?
            .broadcast_add(self.weight(&format!("{name}.bias"))?)
    }

    fn prelu(&self, x: &Tensor, name: &str) -> TensorResult<Tensor> {
        x.relu()?
            .add(&x.minimum(0f32)?.broadcast_mul(self.weight(name)?)?)
    }

    fn encode(&self, input: &[f32]) -> TensorResult<(Tensor, Tensor)> {
        let frames = input
            .windows(16)
            .step_by(8)
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let n = frames.len() / 16;
        let frames = Tensor::from_vec(frames, (n, 16), &Device::Cpu)?;
        let encoded = self.linear(&frames, "enc.conv1d")?.relu()?;
        let x = self.norm(&encoded, "mask_net.norm", &[0, 1], 1e-8)?;
        let x = self.linear(&x, "mask_net.conv1d_encoder")?;
        let angles = angles(n, self.weight("mask_net.pos_enc.inv_freq")?)?;
        let embedding = Tensor::cat(&[angles.sin()?, angles.cos()?], 1)?
            .broadcast_mul(self.weight("mask_net.pos_enc.scale")?)?;
        Ok((encoded, x.add(&embedding)?))
    }

    fn feed_forward(&self, x: &Tensor, name: &str) -> TensorResult<Tensor> {
        let normalized = if let Some(g) = self.weights.get(&format!("{name}.mdl.0.g")) {
            let rms = x.sqr()?.mean_keepdim(1)?.sqrt()?.maximum(1e-5f32)?;
            x.broadcast_div(&rms)?.broadcast_mul(g)?
        } else {
            self.norm(x, &format!("{name}.mdl.0"), &[1], 1e-5)?
        };
        let projected = self.linear(&normalized, &format!("{name}.mdl.1"))?.silu()?;
        let kernel = self.weight(&format!("{name}.mdl.3.sequential.1.conv.weight"))?;
        projected.add(&grouped_conv(&projected, kernel, 1)?)
    }

    fn flash(&self, input: &Tensor, name: &str) -> TensorResult<Tensor> {
        let n = input.dim(0)?;
        let previous = input
            .narrow(1, 0, 256)?
            .narrow(0, 0, n - 1)?
            .pad_with_zeros(0, 1, 0)?;
        let shifted = Tensor::cat(&[previous, input.narrow(1, 256, 256)?], 1)?;
        let hidden = self.feed_forward(&shifted, &format!("{name}.to_hidden"))?;
        let qk = self.feed_forward(&shifted, &format!("{name}.to_qk"))?;
        let angle = angles(n, self.weight(&format!("{name}.rotary_pos_emb.freqs"))?)?;
        let gamma = self.weight(&format!("{name}.qk_offset_scale.gamma"))?;
        let beta = self.weight(&format!("{name}.qk_offset_scale.beta"))?;
        let head = |i| -> TensorResult<Tensor> {
            let x = qk
                .broadcast_mul(&gamma.get(i)?)?
                .broadcast_add(&beta.get(i)?)?;
            rotary(&x, &angle)
        };
        let padded = n.next_multiple_of(GROUP);
        let grouped = |x: &Tensor| {
            x.pad_with_zeros(0, 0, padded - n)?
                .reshape((padded / GROUP, GROUP, x.dim(1)?))
        };
        // Padding adds only zero keys/values. Its length is excluded from the linear divisor.
        let sim = grouped(&head(0)?)?.matmul(&grouped(&head(2)?)?.transpose(1, 2)?)?;
        let attention = (sim / GROUP as f64)?.relu()?.sqr()?;
        let local = attention
            .matmul(&grouped(&hidden)?)?
            .reshape((padded, 2048))?
            .narrow(0, 0, n)?;
        let kv = (head(3)?.t()?.matmul(&hidden)? / n as f64)?;
        let attended = local.add(&head(1)?.matmul(&kv)?)?;
        let gate = sigmoid(
            &attended
                .narrow(1, 0, 1024)?
                .mul(&hidden.narrow(1, 1024, 1024)?)?,
        )?;
        let gated = attended
            .narrow(1, 1024, 1024)?
            .mul(&hidden.narrow(1, 0, 1024)?)?
            .mul(&gate)?;
        input.add(&self.feed_forward(&gated, &format!("{name}.to_out"))?)
    }

    fn fsmn(&self, input: &Tensor, name: &str) -> TensorResult<Tensor> {
        let projected = self.prelu(
            &self.linear(input, &format!("{name}.conv1.0"))?,
            &format!("{name}.conv1.1.weight"),
        )?;
        let x = self.norm(&projected, &format!("{name}.norm1"), &[1], 1e-5)?;
        let u = self.feed_forward(&x, &format!("{name}.gated_fsmn.to_u"))?;
        let v = self.feed_forward(&x, &format!("{name}.gated_fsmn.to_v"))?;
        let prefix = format!("{name}.gated_fsmn.fsmn");
        let linear = self.linear(&u, &format!("{prefix}.linear"))?.relu()?;
        let projected = self.linear(&linear, &format!("{prefix}.project"))?;
        let dense = |x: &Tensor, i| -> TensorResult<Tensor> {
            let conv = grouped_conv(x, self.weight(&format!("{prefix}.conv.conv{i}.weight"))?, i)?;
            let normalized = self.norm(&conv, &format!("{prefix}.conv.norm{i}"), &[0], 1e-5)?;
            self.prelu(&normalized, &format!("{prefix}.conv.prelu{i}.weight"))
        };
        let first = dense(&projected, 1)?;
        let second = dense(&Tensor::cat(&[first, projected], 1)?, 2)?;
        let gated = u.add(&second)?.mul(&v)?.add(&x)?;
        let normalized = self.norm(&gated, &format!("{name}.norm2"), &[1], 1e-5)?;
        input.add(&self.linear(&normalized, &format!("{name}.conv2"))?)
    }

    fn decode(
        &self,
        x: Tensor,
        residual: Tensor,
        encoded: Tensor,
        samples: usize,
    ) -> TensorResult<[Vec<f32>; 3]> {
        let x = self.norm(&x, "mask_net.mdl.intra_mdl.norm", &[1], 1e-6)?;
        let x = self
            .norm(&x, "mask_net.mdl.intra_norm", &[0, 1], 1e-8)?
            .add(&residual)?;
        let projected = self.linear(
            &self.prelu(&x, "mask_net.prelu.weight")?,
            "mask_net.conv1d_out",
        )?;
        let decoder = self.weight("dec.weight")?.reshape((512, 16))?;
        let mut outputs = std::array::from_fn(|_| vec![0.; samples]);
        for (i, output) in outputs.iter_mut().enumerate() {
            let channel = projected.narrow(1, 512 * i, 512)?.contiguous()?;
            let values = self.linear(&channel, "mask_net.output.0")?.tanh()?;
            let gate = sigmoid(&self.linear(&channel, "mask_net.output_gate.0")?)?;
            let mask = self
                .linear(&values.mul(&gate)?, "mask_net.conv1_decoder")?
                .relu()?;
            let frames = mask
                .mul(&encoded)?
                .matmul(&decoder)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (j, frame) in frames.as_chunks::<16>().0.iter().enumerate() {
                for (sample, tap) in output[8 * j..].iter_mut().zip(frame) {
                    *sample += tap;
                }
            }
        }
        Ok(outputs)
    }
}

fn sigmoid(x: &Tensor) -> TensorResult<Tensor> {
    (x.neg()?.exp()? + 1.)?.recip()
}

fn angles(n: usize, freqs: &Tensor) -> TensorResult<Tensor> {
    Tensor::arange(0f32, n as f32, &Device::Cpu)?
        .reshape((n, 1))?
        .broadcast_mul(freqs)
}

fn rotary(x: &Tensor, angles: &Tensor) -> TensorResult<Tensor> {
    let n = x.dim(0)?;
    let pairs = x.narrow(1, 0, 32)?.reshape((n, 16, 2))?;
    let a = pairs.narrow(2, 0, 1)?;
    let b = pairs.narrow(2, 1, 1)?;
    let rotated = Tensor::cat(&[b.neg()?, a], 2)?;
    let first = pairs
        .broadcast_mul(&angles.cos()?.unsqueeze(2)?)?
        .add(&rotated.broadcast_mul(&angles.sin()?.unsqueeze(2)?)?)?
        .reshape((n, 32))?;
    Tensor::cat(&[first, x.narrow(1, 32, 96)?], 1)
}

// Avoid thousands of separate tiny matrix products for depthwise convolution.
// PyTorch groups consecutive input channels even in the second, two-input FSMN layer.
fn grouped_conv(x: &Tensor, weights: &Tensor, dilation: usize) -> TensorResult<Tensor> {
    let (n, channels) = x.dims2()?;
    let groups = weights.dim(0)?;
    let width = weights.dim(1)?;
    let taps = weights.dim(2)?;
    let x = x.flatten_all()?.to_vec1::<f32>()?;
    let weights = weights
        .reshape((groups, width, taps))?
        .transpose(1, 2)?
        .transpose(0, 1)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut output = vec![0f32; n * groups];
    for (k, kernel) in weights.chunks_exact(channels).enumerate() {
        let offset = (k as isize - (taps / 2) as isize) * dilation as isize;
        let src = offset.max(0) as usize;
        let dst = (-offset).max(0) as usize;
        if src.max(dst) >= n {
            continue;
        }
        let inputs = x[src * channels..].chunks_exact(channels);
        for (row, out) in inputs.zip(output[dst * groups..].chunks_exact_mut(groups)) {
            if width == 1 {
                for ((o, a), b) in out.iter_mut().zip(row).zip(kernel) {
                    *o += a * b;
                }
            } else {
                for ((o, a), b) in out
                    .iter_mut()
                    .zip(row.as_chunks::<2>().0)
                    .zip(kernel.as_chunks::<2>().0)
                {
                    *o += a[0] * b[0] + a[1] * b[1];
                }
            }
        }
    }
    Tensor::from_vec(output, (n, groups), &Device::Cpu)
}

#[cfg(all(target_os = "macos", test))]
#[test]
#[ignore = "compares portable CPU and MLX with SPEAKERDESK_THREE_FIXTURES"]
fn portable_matches_mlx() {
    let root = std::path::PathBuf::from(std::env::var_os("SPEAKERDESK_THREE_FIXTURES").unwrap());
    let mut cpu = ThreeNetwork::load_three(&root.join("model")).unwrap();
    let mut mlx = super::network::ThreeNetwork::load_three(&root.join("model")).unwrap();
    let mut wav = hound::WavReader::open(root.join("trial/mix.wav")).unwrap();
    let mix = wav
        .samples::<i16>()
        .skip(20000)
        .take(4601)
        .map(|s| s.unwrap() as f32 / 32768.)
        .collect::<Vec<_>>();
    let cancel = AtomicBool::new(false);
    let reference = mlx.separate_three(&mix, &cancel).unwrap();
    let output = cpu.separate_three(&mix, &cancel).unwrap();
    for (a, b) in output.iter().zip(reference.iter()) {
        let error = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>();
        let energy = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
        let normalized = (error / energy).sqrt();
        eprintln!("relative RMS error {normalized}");
        assert!(normalized < 0.002);
    }
}
