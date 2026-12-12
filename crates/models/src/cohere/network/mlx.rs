//! MLX Community's 6-bit Cohere Transcribe 2 Nano and full graphs.
//! Reference architecture: Cohere ASR v2, Transformers and mlx-audio.
//! One verified inventory per variant. The pinned hashes cover every tensor layout.
use super::super::{
    EOS_TOKEN_ID,
    features::Features,
    layers::{BF16, Weights, heads, scalar},
};
use crate::weights::{error, verify};
use mlx_rs::{
    Array, Dtype,
    error::Exception,
    fast::{self, ScaledDotProductAttentionMask::Causal},
    nn,
    ops::{self, indexing::IndexOp},
};
use speakerdesk_core::{error::ChildError, ipc::AsrText, languages};
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use tokenizers::Tokenizer;

type Tensor = Result<Array, Exception>;

#[derive(Default)]
struct Cache {
    past: Option<(Array, Array)>,
    cross: Option<(Array, Array)>,
}

pub struct Network {
    weights: Weights,
    features: Features,
    tokenizer: Tokenizer,
    alignment: Tokenizer,
    encoder_layers: usize,
    decoder_layers: usize,
    boundary_layer: usize,
}

/// Request-local decoder state. A one-shot request cannot replace the suspended session.
pub struct Session {
    encoded: Option<Array>,
    caches: Vec<Cache>,
    input: Vec<u32>,
    tokens: Vec<u32>,
    done: bool,
}

fn validate_crop(pcm: &[f32], padding: (u32, u32)) -> Result<(), ChildError> {
    if ![0, 3200].contains(&padding.0)
        || ![0, 3200].contains(&padding.1)
        || pcm.len() + padding.0 as usize + padding.1 as usize > 35 * 16000
        || pcm.iter().any(|x| !x.is_finite())
    {
        return Err(error("invalid Cohere crop or boundary padding"));
    }
    Ok(())
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), ChildError> {
    if cancel.load(Ordering::Acquire) {
        return Err(ChildError::Cancelled);
    }
    Ok(())
}

struct TimingInputs {
    mel: Array,
    timestamps: Array,
    boundaries: Array,
}

impl Network {
    pub fn load(directory: &Path) -> Result<Self, ChildError> {
        Self::load_variant(directory, "nano")
    }

    pub(super) fn load_variant(directory: &Path, variant: &str) -> Result<Self, ChildError> {
        let (digest, encoder_layers, decoder_layers, boundary_layer) = match variant {
            "nano" => (
                speakerdesk_core::timing_policy::NANO.model_sha256,
                24,
                4,
                18,
            ),
            #[cfg(test)]
            "full" => (
                "dcf851bfeab9fdba574b3427e75620da818b1ad3d6f56a2392b1c75f98dc6ba1",
                48,
                8,
                24,
            ),
            _ => return Err(error("expected nano or full")),
        };
        verify(
            directory,
            &[
                ("model.safetensors", digest),
                (
                    "tokenizer.json",
                    "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
                ),
                (
                    "alignment_tokenizer/tokenizer.json",
                    "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
                ),
            ],
        )?;
        Ok(Self {
            weights: Array::load_safetensors(directory.join("model.safetensors")).map_err(error)?,
            features: Features::new(),
            tokenizer: Tokenizer::from_file(directory.join("tokenizer.json")).map_err(error)?,
            alignment: Tokenizer::from_file(directory.join("alignment_tokenizer/tokenizer.json"))
                .map_err(error)?,
            encoder_layers,
            decoder_layers,
            boundary_layer,
        })
    }

    fn linear(&self, x: &Array, name: &str) -> Tensor {
        let w = &self.weights;
        let y = ops::quantized_matmul(
            x,
            &w[&format!("{name}.weight")],
            &w[&format!("{name}.scales")],
            &w[&format!("{name}.biases")],
            true,
            64,
            6,
        )?;
        match w.get(&format!("{name}.bias")) {
            Some(b) => y.add(b),
            None => Ok(y),
        }
    }

    fn rms(&self, x: &Array, name: &str) -> Tensor {
        fast::rms_norm(
            x,
            Some(&self.weights[&format!("{name}.weight")]),
            2.4414063e-10,
        )
    }

    fn ff(&self, x: &Array, name: &str) -> Tensor {
        let gate = nn::silu(self.linear(x, &format!("{name}.gate_proj"))?)?;
        let up = self.linear(x, &format!("{name}.up_proj"))?;
        self.linear(&gate.multiply(up)?, &format!("{name}.down_proj"))
    }

    fn attention(
        &self,
        x: &Array,
        name: &str,
        memory: Option<&Array>,
        mut cache: Option<&mut Cache>,
    ) -> Tensor {
        let mut q = self.rms(
            &heads(self.linear(x, &format!("{name}.q_proj"))?, 8)?,
            &format!("{name}.q_norm"),
        )?;
        let cross = memory.is_some();
        let causal = !cross && cache.is_some() && x.dim(1) > 1;
        let (mut k, mut v) = if let Some(kv) = memory.and_then(|_| cache.as_ref()?.cross.as_ref()) {
            kv.clone()
        } else {
            let source = memory.unwrap_or(x);
            let count = if !cross && cache.is_some() { 4 } else { 8 };
            let k = self.rms(
                &heads(self.linear(source, &format!("{name}.k_proj"))?, count)?,
                &format!("{name}.k_norm"),
            )?;
            let v = heads(self.linear(source, &format!("{name}.v_proj"))?, count)?;
            if cross && let Some(state) = cache.as_mut() {
                state.cross = Some((k.clone(), v.clone()));
            }
            (k, v)
        };
        let width = q.dim(3);
        if !cross {
            let past = cache.as_mut().and_then(|c| c.past.take());
            let offset = past.as_ref().map_or(0, |(k, _)| k.dim(2));
            q = fast::rope(q, width, false, 10000., 1., offset, None)?;
            k = fast::rope(k, width, false, 10000., 1., offset, None)?;
            if let Some((prev_k, prev_v)) = past {
                k = ops::concatenate(&[prev_k, k], 2)?;
                v = ops::concatenate(&[prev_v, v], 2)?;
            }
            if let Some(state) = cache {
                state.past = Some((k.clone(), v.clone()));
            }
        }
        let y = fast::scaled_dot_product_attention(
            q,
            k,
            v,
            1.0 / (width as f32).sqrt(),
            causal.then_some(Causal),
            None,
        )?;
        self.linear(
            &y.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[1, x.dim(1), -1])?,
            &format!("{name}.o_proj"),
        )
    }

    fn conv(&self, x: &Array, name: &str, groups: i32, dilation: i32) -> Tensor {
        let weight = &self.weights[&format!("{name}.weight")];
        ops::conv1d(
            x,
            weight,
            1,
            dilation * (weight.dim(1) / 2),
            dilation,
            groups,
        )?
        .add(&self.weights[&format!("{name}.bias")])
    }

    fn block(&self, input: &Array, name: &str) -> Tensor {
        let ff = |x: &Array, i| {
            let y = self.ff(
                &self.rms(x, &format!("{name}.norm_feed_forward{i}"))?,
                &format!("{name}.feed_forward{i}"),
            )?;
            x.add(y.multiply(scalar(0.5, &y)?)?)
        };
        let x = ff(input, 1)?;
        let x = x.add(self.attention(
            &self.rms(&x, &format!("{name}.norm_self_att"))?,
            &format!("{name}.self_attn"),
            None,
            None,
        )?)?;
        let y = self.conv(
            &self.rms(&x, &format!("{name}.norm_conv"))?,
            &format!("{name}.conv.pointwise_conv1"),
            1,
            1,
        )?;
        let d = x.dim(2);
        let y = y
            .index((.., .., ..d))
            .multiply(ops::sigmoid(y.index((.., .., d..)))?)?;
        let y = self.conv(&y, &format!("{name}.conv.depthwise_conv"), d, 1)?;
        let param = |p: &str| &self.weights[&format!("{name}.conv.norm.{p}")];
        let y = y
            .subtract(param("running_mean"))?
            .divide(param("running_var").add(scalar(1e-5, &y)?)?.sqrt()?)?
            .multiply(param("weight"))?
            .add(param("bias"))?;
        ff(
            &x.add(self.conv(&nn::silu(y)?, &format!("{name}.conv.pointwise_conv2"), 1, 1)?)?,
            2,
        )
    }

    fn subsample(&self, mel: &Array) -> Tensor {
        // This is a single unpadded crop. Drop the synthetic STFT tail before
        // convolution so no key/value or timing score can refer to that frame.
        let mut x = mel.reshape(&[1, mel.dim(1), 128, 1])?;
        for (index, stride, groups) in [(0, 2, 1), (2, 2, 256), (3, 1, 1), (5, 2, 256), (6, 1, 1)] {
            let name = format!("model.encoder.subsampler.layers.{index}");
            let pad = stride - 1;
            x = ops::conv2d(
                x,
                &self.weights[&format!("{name}.weight")],
                (stride, stride),
                (pad, pad),
                None,
                groups,
            )?
            .add(&self.weights[&format!("{name}.bias")])?;
            if groups == 1 {
                x = nn::silu(x)?;
            }
        }
        self.linear(
            &x.transpose_axes(&[0, 1, 3, 2])?
                .reshape(&[1, x.dim(1), 4096])?,
            "model.encoder.subsampler.linear",
        )
    }

    fn run_layers(
        &self,
        mut x: Array,
        layers: std::ops::Range<usize>,
        cancel: &AtomicBool,
    ) -> Result<Array, ChildError> {
        for i in layers {
            check_cancel(cancel)?;
            x = self
                .block(&x, &format!("model.encoder.layers.{i}"))
                .map_err(error)?;
            x.eval().map_err(error)?;
        }
        Ok(x)
    }

    // Timing stops at the second acoustic head. Only transcription executes
    // the remaining encoder layers and the decoder projection.
    fn timing_inputs(&self, pcm: &[f32], cancel: &AtomicBool) -> Result<TimingInputs, ChildError> {
        let (mel, valid) = self.features.extract(pcm).map_err(error)?;
        let mel = mel
            .index((.., ..valid as i32, ..))
            .as_dtype(BF16)
            .map_err(error)?;
        let x = self.subsample(&mel).map_err(error)?;
        let timestamps = self.run_layers(x, 0..9, cancel)?;
        let boundaries = self.run_layers(timestamps.clone(), 9..self.boundary_layer + 1, cancel)?;
        Ok(TimingInputs {
            mel,
            timestamps,
            boundaries,
        })
    }

    fn encode(&self, pcm: &[f32], cancel: &AtomicBool) -> Result<Array, ChildError> {
        let x = self.timing_inputs(pcm, cancel)?.boundaries;
        let x = self.run_layers(x, self.boundary_layer + 1..self.encoder_layers, cancel)?;
        self.linear(
            &self.rms(&x, "model.encoder.out_norm").map_err(error)?,
            "model.decoder.proj",
        )
        .map_err(error)
    }

    fn next_token(
        &self,
        ids: &[u32],
        memory: &Array,
        caches: &mut [Cache],
    ) -> Result<u32, Exception> {
        let ids = Array::from_slice(ids, &[ids.len() as i32]);
        let lookup = |name: &str| {
            self.weights[&format!("model.decoder.embed_tokens.{name}")].take_axis(&ids, 0)
        };
        let mut x = ops::dequantize(
            lookup("weight")?,
            lookup("scales")?,
            &lookup("biases")?,
            64,
            6,
        )?
        .reshape(&[1, -1, 1024])?;
        for (i, cache) in caches.iter_mut().enumerate() {
            let name = format!("model.decoder.layers.{i}");
            let y = self.rms(&x, &format!("{name}.input_layernorm"))?;
            x = x.add(self.attention(&y, &format!("{name}.self_attn"), None, Some(cache))?)?;
            let y = self.rms(&x, &format!("{name}.post_attention_layernorm"))?;
            x = x.add(self.attention(
                &y,
                &format!("{name}.encoder_attn"),
                Some(memory),
                Some(cache),
            )?)?;
            let y = self.rms(&x, &format!("{name}.final_layernorm"))?;
            x = x.add(self.ff(&y, &format!("{name}.mlp"))?)?;
        }
        let last = self.rms(&x.index((.., x.dim(1) - 1, ..)), "model.decoder.norm")?;
        let logits = self.linear(&last, "model.decoder.embed_tokens")?;
        let token = ops::indexing::argmax(logits, None)?;
        token.eval()?;
        Ok(token.item_exact::<u32>())
    }

    pub fn begin(
        &self,
        pcm: &[f32],
        language: &str,
        padding: (u32, u32),
        cancel: &AtomicBool,
    ) -> Result<Session, ChildError> {
        if !languages::is_supported(language) && language != languages::AUTOMATIC {
            return Err(error("unsupported Cohere language"));
        }
        validate_crop(pcm, padding)?;
        check_cancel(cancel)?;
        let language = if language == languages::AUTOMATIC {
            "unklang"
        } else {
            language
        };
        let prompt = [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|verbatim|>",
            &format!("<|{language}|>"),
        ];
        let input = prompt
            .iter()
            .map(|p| {
                self.tokenizer
                    .token_to_id(p)
                    .ok_or_else(|| error("missing Cohere prompt token"))
            })
            .collect::<Result<_, _>>()?;
        // A partial acoustic frame cannot be made into speech by boundary padding.
        let encoded = if pcm.len() < 160 {
            None
        } else if padding == (0, 0) {
            Some(self.encode(pcm, cancel)?)
        } else {
            let mut padded = vec![0.; padding.0 as usize];
            padded.extend_from_slice(pcm);
            padded.resize(padded.len() + padding.1 as usize, 0.);
            Some(self.encode(&padded, cancel)?)
        };
        Ok(Session {
            encoded,
            caches: (0..self.decoder_layers).map(|_| Cache::default()).collect(),
            input,
            tokens: Vec::new(),
            done: false,
        })
    }

    /// Yield after each token so the live worker can resume primary work.
    pub fn step(
        &self,
        session: &mut Session,
        cancel: &AtomicBool,
    ) -> Result<Option<AsrText>, ChildError> {
        check_cancel(cancel)?;
        if session.done {
            return Err(error("completed Cohere session"));
        }
        if let Some(encoded) = &session.encoded
            && session.tokens.len() < 448
        {
            let token = self
                .next_token(&session.input, encoded, &mut session.caches)
                .map_err(error)?;
            check_cancel(cancel)?;
            if token != EOS_TOKEN_ID {
                session.tokens.push(token);
                session.input.clear();
                session.input.push(token);
                return Ok(None);
            }
        }
        session.done = true;
        let raw_text = self
            .tokenizer
            .decode(&session.tokens, true)
            .map_err(error)?;
        Ok(Some(AsrText {
            text: raw_text.trim().to_owned(),
            raw_text,
            token_count: session.tokens.len() as u32,
        }))
    }

    pub fn transcribe(
        &self,
        pcm: &[f32],
        language: &str,
        padding: (u32, u32),
        cancel: &AtomicBool,
    ) -> Result<AsrText, ChildError> {
        let mut session = self.begin(pcm, language, padding, cancel)?;
        loop {
            if let Some(text) = self.step(&mut session, cancel)? {
                return Ok(text);
            }
        }
    }

    /// Edited text is authoritative. Score its own unpadded audio crop without
    /// generating any decoder tokens or borrowing a suspended session's memory.
    pub fn align(
        &self,
        pcm: &[f32],
        text: &str,
        cancel: &AtomicBool,
    ) -> Result<Vec<speakerdesk_core::ipc::TimedUnit>, ChildError> {
        validate_crop(pcm, (0, 0))?;
        if pcm.len() < 160
            || text.chars().count() > speakerdesk_core::limits::MAX_SEGMENT_TEXT_CHARS
        {
            return Err(error("invalid Cohere alignment input"));
        }
        check_cancel(cancel)?;
        if !text.trim().is_empty() && pcm.iter().all(|x| *x == pcm[0]) {
            return Err(error("cannot align words to a constant signal"));
        }
        let inputs = self.timing_inputs(pcm, cancel)?;
        check_cancel(cancel)?;
        let (ctc, boundary) = self.timing_scores(&inputs).map_err(error)?;
        check_cancel(cancel)?;
        let spans = super::timing::align(
            text,
            &self.alignment,
            ctc.as_slice::<f32>(),
            boundary.as_slice::<f32>(),
            pcm.len(),
        )
        .ok_or_else(|| error("invalid Cohere timing scores or labels"))?;
        check_cancel(cancel)?;
        Ok(spans)
    }

    /// Both auxiliary heads operate in Float32. Only run them on request.
    fn timing_scores(&self, input: &TimingInputs) -> Result<(Array, Array), Exception> {
        let ctc = self.conv(
            &input.timestamps.as_dtype(Dtype::Float32)?,
            "word_timestamp_head.8",
            1,
            1,
        )?;
        let weight = |name: &str| &self.weights[&format!("word_boundary_head.{name}")];
        let projected = input
            .boundaries
            .as_dtype(Dtype::Float32)?
            .matmul(weight("encoder_projection.weight").t())?
            .add(weight("encoder_projection.bias"))?
            .reshape(&[1, -1, 1, 256])?
            .add(weight("subframe_embeddings"))?
            .reshape(&[1, -1, 256])?;
        let mel = input.mel.as_dtype(Dtype::Float32)?;
        let mut x = projected.index((.., ..mel.dim(1), ..)).add(self.conv(
            &mel,
            "word_boundary_head.mel_projection",
            1,
            1,
        )?)?;
        for (i, dilation) in [1, 2, 4, 8].into_iter().enumerate() {
            let name = format!("word_boundary_head.blocks.{i}");
            // One group over both time and channel, then channel-wise affine.
            let y = fast::layer_norm(x.reshape(&[1, -1])?, None, None, 1e-5)?
                .reshape(x.shape())?
                .multiply(&self.weights[&format!("{name}.norm.weight")])?
                .add(&self.weights[&format!("{name}.norm.bias")])?;
            let y = nn::gelu(self.conv(&y, &format!("{name}.conv"), 1, dilation)?)?;
            x = x.add(self.conv(&y, &format!("{name}.pointwise_conv"), 1, 1)?)?;
        }
        let boundary = self.conv(&x, "word_boundary_head.classifier", 1, 1)?;
        ctc.eval()?;
        boundary.eval()?;
        Ok((ctc, boundary))
    }
}
