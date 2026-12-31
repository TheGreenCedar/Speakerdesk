//! Cohere Transcribe 2 Nano. The encoder returns speech and both timing heads.
//! The cached decoder owns no audio or state across requests.
#[path = "network/timing.rs"]
mod timing;
const ENCODER: &str = "encoder_model_q4";
pub(crate) const DECODER: &str = "decoder_model_merged_q4";

use super::features::Features;
use crate::{
    onnx_runtime::{Backend, ModelAdmission, error},
    operation::Operation,
};
use ort::{
    session::{Session as Graph, SessionInputValue, SessionOutputs},
    value::{DynValue, Tensor, TensorElementType, ValueType},
};
use speakerdesk_core::{error::ChildError, ipc::AsrText};
use std::path::Path;

const MAX_SAMPLES: usize = 35 * 16000;
const MAX_TOKENS: usize = 448;
const VOCABULARY: usize = 16384;

struct Encoded {
    hidden: DynValue,
    ctc: DynValue,
    boundary: DynValue,
}

pub struct Network {
    encoder: Graph,
    #[cfg(target_os = "linux")]
    cpu_fallback: Option<Backend>,
    decoder: Graph,
    #[cfg(target_os = "linux")]
    decoder_fallback: Option<Backend>,
    alignment: tokenizers::Tokenizer,
    features: Features,
    tokenizer: tokenizers::Tokenizer,
    _admission: ModelAdmission,
}

/// Encoded crop and native, owned KV tensors live only for this request.
pub struct Session {
    encoded: Option<DynValue>,
    encoded_frames: usize,
    caches: Vec<DynValue>,
    tokens: Vec<u32>,
    input: Vec<u32>,
    offset: usize,
    done: bool,
}

impl Network {
    pub fn load(directory: &Path, backend: &Backend) -> Result<Self, ChildError> {
        let admission = crate::onnx_runtime::admit_model(directory, super::MODEL_ID)?;
        let directory = admission.directory();
        let tokenizer =
            tokenizers::Tokenizer::from_file(directory.join("tokenizer.json")).map_err(error)?;
        for &(language, _) in speakerdesk_core::languages::LANGUAGES {
            super::prompt(&tokenizer, language)
                .ok_or_else(|| error("missing Cohere prompt token"))?;
        }
        #[cfg(target_os = "linux")]
        let (encoder, cpu_fallback) = match backend.accelerated_speech(&admission, ENCODER) {
            Some(encoder) => (encoder, Some(backend.clone())),
            None => (backend.load_cohere(&admission, ENCODER)?, None),
        };
        #[cfg(windows)]
        let encoder = backend.load_cohere(&admission, ENCODER)?;
        #[cfg(target_os = "linux")]
        let (decoder, decoder_fallback) = match backend.accelerated_speech(&admission, DECODER) {
            Some(decoder) => (decoder, Some(backend.clone())),
            None => (backend.load_cohere(&admission, DECODER)?, None),
        };
        #[cfg(windows)]
        let decoder = backend.load_cohere(&admission, DECODER)?;
        Ok(Self {
            #[cfg(target_os = "linux")]
            decoder_fallback,
            encoder,
            #[cfg(target_os = "linux")]
            cpu_fallback,
            decoder,
            alignment: tokenizers::Tokenizer::from_file(directory.join("alignment-tokenizer.json"))
                .map_err(error)?,
            features: Features::new(),
            tokenizer,
            _admission: admission,
        })
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn uses_vulkan(&self) -> bool {
        self.cpu_fallback.is_some()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn decoder_uses_vulkan(&self) -> bool {
        self.decoder_fallback.is_some()
    }

    fn encode(&mut self, pcm: &[f32], op: &Operation) -> Result<Encoded, ChildError> {
        op.check()?;
        let (mut features, frames) = self.features.extract(pcm).map_err(error)?;
        // This graph is unpadded. Do not give it the frontend's trailing FFT frame.
        features.truncate(frames * 128);
        let features = Tensor::from_array(([1, frames, 128], features)).map_err(error)?;
        let encode = |graph: &mut Graph| {
            let mut output = run(
                graph,
                vec![("input_features".into(), (&features).into())],
                op,
            )?;
            let steps = frames.div_ceil(8) as i64;
            let mut get = |name: &str, shape: &[i64]| {
                let tensor = take(&mut output, name)?;
                expect_tensor(&tensor, TensorElementType::Float32, shape, name)?;
                if tensor
                    .try_extract_tensor::<f32>()
                    .map_err(error)?
                    .1
                    .iter()
                    .any(|x| !x.is_finite())
                {
                    return Err(error(format!("nonfinite Nano output: {name}")));
                }
                Ok(tensor)
            };
            Ok::<_, ChildError>(Encoded {
                hidden: get("last_hidden_state", &[1, steps, 1024])?,
                ctc: get("word_timestamp_logits", &[1, steps, 14965])?,
                boundary: get("word_boundary_logits", &[1, frames as i64, 2])?,
            })
        };
        let result = encode(&mut self.encoder);
        #[cfg(target_os = "linux")]
        if let Err(cause) = &result
            && let Some(backend) = &self.cpu_fallback
        {
            op.check()?;
            eprintln!("Vulkan speech encoding failed, retrying on CPU: {cause}");
            self.encoder = backend.load_cohere(&self._admission, ENCODER)?;
            self.cpu_fallback = None;
            return encode(&mut self.encoder);
        }
        result
    }

    pub fn align(
        &mut self,
        pcm: &[f32],
        text: &str,
        op: &Operation,
    ) -> Result<Vec<speakerdesk_core::ipc::TimedUnit>, ChildError> {
        if !(160..=MAX_SAMPLES).contains(&pcm.len())
            || text.chars().count() > speakerdesk_core::limits::MAX_SEGMENT_TEXT_CHARS
            || (!text.trim().is_empty() && pcm.iter().all(|x| *x == pcm[0]))
        {
            return Err(error("invalid Cohere alignment input"));
        }
        let encoded = self.encode(pcm, op)?;
        let result = timing::align(
            text,
            &self.alignment,
            encoded.ctc.try_extract_tensor::<f32>().map_err(error)?.1,
            encoded
                .boundary
                .try_extract_tensor::<f32>()
                .map_err(error)?
                .1,
            pcm.len(),
        )
        .ok_or_else(|| error("invalid Cohere timing scores or labels"))?;
        op.check()?;
        Ok(result)
    }

    pub fn begin(
        &mut self,
        pcm: &[f32],
        language: &str,
        padding: (u32, u32),
        op: &Operation,
    ) -> Result<Session, ChildError> {
        validate_crop(pcm, language, padding)?;
        op.check()?;
        let mut session = Session {
            encoded: None,
            encoded_frames: 0,
            caches: Vec::new(),
            tokens: Vec::new(),
            input: super::prompt(&self.tokenizer, language)
                .ok_or_else(|| error("missing Cohere prompt token"))?,
            offset: 0,
            done: false,
        };
        if pcm.len() < 160 {
            return Ok(session);
        }
        let mut padded = vec![0.; padding.0 as usize];
        padded.extend_from_slice(pcm);
        padded.resize(padded.len() + padding.1 as usize, 0.);
        session.encoded_frames = (padded.len() / 160).div_ceil(8);
        session.encoded = Some(self.encode(&padded, op)?.hidden);
        for (_, heads) in cache_names() {
            let empty =
                Tensor::from_array(([1, heads, 0, 128], Vec::<f32>::new())).map_err(error)?;
            session.caches.push(empty.into_dyn());
        }
        Ok(session)
    }

    pub fn step(&mut self, s: &mut Session, op: &Operation) -> Result<Option<AsrText>, ChildError> {
        let result = self.decode(s, op);
        #[cfg(target_os = "linux")]
        if let Err(cause) = &result
            && !s.done
            && let Some(backend) = &self.decoder_fallback
        {
            op.check()?;
            eprintln!("Vulkan decoding failed, retrying the same token on CPU: {cause}");
            self.decoder = backend.load_cohere(&self._admission, DECODER)?;
            self.decoder_fallback = None;
            return self.decode(s, op);
        }
        result
    }
    fn decode(
        &mut self,
        session: &mut Session,
        operation: &Operation,
    ) -> Result<Option<AsrText>, ChildError> {
        operation.check()?;
        if session.done {
            return Err(error("completed Cohere session"));
        }
        let mut repeated = false;
        if session.tokens.len() < MAX_TOKENS
            && let Some(encoded) = &session.encoded
        {
            let length = session.input.len();
            let total = session.offset + length;
            let tokens = Tensor::from_array((
                [1, length],
                session
                    .input
                    .iter()
                    .map(|&token| i64::from(token))
                    .collect::<Vec<_>>(),
            ))
            .map_err(error)?;
            let mut inputs = vec![
                ("input_ids".into(), SessionInputValue::from(tokens)),
                ("encoder_hidden_states".into(), encoded.into()),
            ];
            for ((name, _), cache) in cache_names().zip(&session.caches) {
                inputs.push((format!("past_key_values.{name}"), cache.into()));
            }
            let mut outputs = run(&mut self.decoder, inputs, operation)?;
            let logits = take(&mut outputs, "logits")?;
            expect_tensor(
                &logits,
                TensorElementType::Float32,
                &[1, 1, VOCABULARY as i64],
                "logits",
            )?;
            let (_, scores) = logits.try_extract_tensor::<f32>().map_err(error)?;
            let token = greedy_token(scores)?;
            let mut caches = Vec::with_capacity(16);
            for (name, heads) in cache_names() {
                let value = take(&mut outputs, &format!("present.{name}"))?;
                let frames = if heads == 4 {
                    total
                } else {
                    session.encoded_frames
                };
                expect_tensor(
                    &value,
                    TensorElementType::Float32,
                    &[1, heads as i64, frames as i64, 128],
                    &name,
                )?;
                caches.push(value);
            }
            operation.check()?;
            if token != super::EOS_TOKEN_ID {
                session.tokens.push(token);
                if super::greedy::has_repetition_loop(&session.tokens) {
                    repeated = true;
                } else {
                    session.caches = caches;
                    session.offset = total;
                    session.input.clear();
                    session.input.push(token);
                    return Ok(None);
                }
            }
        }
        operation.check()?;
        let text = self
            .tokenizer
            .decode(&session.tokens, true)
            .map_err(error)?;
        session.done = true;
        Ok(Some(AsrText {
            raw_text: text.clone(),
            text,
            token_count: if repeated {
                MAX_TOKENS as u32
            } else {
                session.tokens.len() as u32
            },
        }))
    }

    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        language: &str,
        padding: (u32, u32),
        operation: &Operation,
    ) -> Result<AsrText, ChildError> {
        let mut session = self.begin(pcm, language, padding, operation)?;
        loop {
            if let Some(text) = self.step(&mut session, operation)? {
                return Ok(text);
            }
        }
    }
}

fn validate_crop(pcm: &[f32], language: &str, padding: (u32, u32)) -> Result<(), ChildError> {
    if !speakerdesk_core::languages::is_supported(language)
        && language != speakerdesk_core::languages::AUTOMATIC
    {
        return Err(error("Cohere requires a supported language"));
    }
    if ![0, 3200].contains(&padding.0)
        || ![0, 3200].contains(&padding.1)
        || pcm.iter().any(|value| !value.is_finite())
    {
        return Err(error("invalid Cohere audio or boundary padding"));
    }
    if pcm.len() > MAX_SAMPLES - padding.0 as usize - padding.1 as usize {
        return Err(error("Cohere crops must not exceed 35 seconds"));
    }
    Ok(())
}

pub(crate) fn cache_names() -> impl Iterator<Item = (String, usize)> {
    (0..4).flat_map(|i| {
        [("decoder", 4), ("encoder", 8)]
            .into_iter()
            .flat_map(move |(kind, heads)| {
                ["key", "value"].map(move |part| (format!("{i}.{kind}.{part}"), heads))
            })
    })
}

fn greedy_token(scores: &[f32]) -> Result<u32, ChildError> {
    if scores.len() != VOCABULARY || scores.iter().any(|score| !score.is_finite()) {
        return Err(error("Cohere decoder returned invalid logits"));
    }
    let mut token = 0;
    for (index, &score) in scores.iter().enumerate().skip(1) {
        if score > scores[token] {
            token = index;
        }
    }
    Ok(token as u32)
}

fn take(outputs: &mut SessionOutputs<'_>, name: &str) -> Result<DynValue, ChildError> {
    outputs
        .remove(name)
        .ok_or_else(|| error(format!("missing Cohere graph output {name}")))
}

fn expect_tensor(
    value: &DynValue,
    element: TensorElementType,
    expected: &[i64],
    name: &str,
) -> Result<(), ChildError> {
    if matches!(value.dtype(), ValueType::Tensor { ty, shape, .. }
        if *ty == element && &shape[..] == expected)
    {
        Ok(())
    } else {
        Err(error(format!(
            "invalid Cohere graph tensor {name}: {:?}",
            value.dtype()
        )))
    }
}

fn run<'a>(
    graph: &'a mut Graph,
    inputs: Vec<(String, SessionInputValue<'_>)>,
    operation: &'a Operation,
) -> Result<SessionOutputs<'a>, ChildError> {
    operation.check()?;
    let result = graph.run_with_options(inputs, operation.run_options()?);
    // An interrupted native run is cancellation, rather than a model failure receipt.
    operation.check()?;
    result.map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_budget_includes_both_boundaries_and_rejects_unknown_languages() {
        let pcm = vec![0.0; MAX_SAMPLES - 6400];
        for &(language, _) in speakerdesk_core::languages::LANGUAGES {
            validate_crop(&pcm, language, (3200, 3200)).unwrap();
        }
        assert!(validate_crop(&vec![0.0; pcm.len() + 1], "en", (3200, 3200)).is_err());
        assert!(validate_crop(&[], "auto", (0, 0)).is_ok());
        assert!(validate_crop(&[], "EN", (0, 0)).is_err());
        assert!(validate_crop(&[], "en", (0, 1)).is_err());
        for sample in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_crop(&[sample], "en", (0, 0)).is_err());
        }
    }

    #[test]
    fn greedy_decoding_keeps_the_first_tie_and_rejects_nonfinite_scores() {
        let mut scores = vec![-100.0; VOCABULARY];
        scores[3] = 5.0;
        scores[4] = 5.0;
        assert_eq!(greedy_token(&scores).unwrap(), super::super::EOS_TOKEN_ID);
        scores[4] = 5.001;
        assert_eq!(greedy_token(&scores).unwrap(), 4);
        scores[0] = f32::NAN;
        assert!(greedy_token(&scores).is_err());
        assert!(greedy_token(&[]).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires SPEAKERDESK_TEST_LINUX_MODELS, a Vulkan GPU and private Linux runtime"]
    fn invalid_vulkan_outputs_retry_the_original_crop_before_decoding() {
        use onnx_rs::ast::TensorProto;
        let root =
            std::path::PathBuf::from(std::env::var_os("SPEAKERDESK_TEST_LINUX_MODELS").unwrap());
        let backend = Backend::for_tests();
        let mut network = Network::load(&root.join(super::super::MODEL_ID), &backend).unwrap();
        assert!(network.uses_vulkan());
        let mut reader = hound::WavReader::new(std::io::Cursor::new(include_bytes!(
            "../../tests/data/two-voice.wav"
        )))
        .unwrap();
        let pcm: Vec<_> = reader
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.)
            .collect();
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/data/cohere-reference.json")).unwrap();
        let frames = (pcm.len() / 160).div_ceil(8);

        // Keep the admitted encoder's I/O contract, substituting constant bad
        // outputs in a separate test graph. The actual CPU retry reads the
        // unchanged, verified encoder and must produce the reference tokens.
        let bytes = std::fs::read(
            network
                ._admission
                .directory()
                .join(format!("{ENCODER}.onnx")),
        )
        .unwrap();
        let mut model = onnx_rs::parse(&bytes).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.onnx");
        for (length, value) in [(frames, f32::NAN), (frames - 1, 0.)] {
            let graph = model.graph.as_mut().unwrap();
            graph.node.clear();
            graph.value_info.clear();
            graph.initializer = vec![
                TensorProto::from_f32(
                    "last_hidden_state",
                    vec![1, length as i64, 1024],
                    vec![value; length * 1024],
                ),
                TensorProto::from_f32(
                    "word_timestamp_logits",
                    vec![1, frames as i64, 14965],
                    vec![0.; frames * 14965],
                ),
                TensorProto::from_f32(
                    "word_boundary_logits",
                    vec![1, (pcm.len() / 160) as i64, 2],
                    vec![0.; pcm.len() / 160 * 2],
                ),
            ];
            std::fs::write(&path, onnx_rs::encode(&model)).unwrap();
            network.encoder = backend.load_unoptimized(&path).unwrap();
            network.cpu_fallback = Some(backend.clone());
            let cancelled = Operation::native().unwrap();
            cancelled.cancel();
            assert!(matches!(
                network.begin(&pcm, "en", (0, 0), &cancelled),
                Err(ChildError::Cancelled)
            ));
            assert!(network.uses_vulkan());
            let op = Operation::native().unwrap();
            let mut session = network.begin(&pcm, "en", (0, 0), &op).unwrap();
            assert!(!network.uses_vulkan());
            assert!(session.tokens.is_empty());
            while network.step(&mut session, &op).unwrap().is_none() {}
            assert_eq!(serde_json::json!(session.tokens), reference["tokens"]);
        }
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires pinned SPEAKERDESK_TEST_COHERE, SPEAKERDESK_TEST_WINDOWS_RUNTIME and DirectML"]
    fn pinned_windows_reference_preserves_tokens_across_resident_requests() {
        let model = std::env::var_os("SPEAKERDESK_TEST_COHERE").expect("model directory");
        let runtime = std::env::var_os("SPEAKERDESK_TEST_WINDOWS_RUNTIME")
            .expect("private runtime directory");
        let backend = Backend::from_directory(Path::new(&runtime)).unwrap();
        let started = std::time::Instant::now();
        let mut network = Network::load(Path::new(&model), &backend).unwrap();
        eprintln!("Cohere Windows load {:?}", started.elapsed());
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/data/cohere-reference.json")).unwrap();
        let expected: Vec<u32> = reference["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u32)
            .collect();
        let mut reader = hound::WavReader::new(std::io::Cursor::new(include_bytes!(
            "../../tests/data/two-voice.wav"
        )))
        .unwrap();
        let pcm: Vec<_> = reader
            .samples::<i16>()
            .map(|sample| f32::from(sample.unwrap()) / 32768.0)
            .collect();
        for run in 0..2 {
            let operation = Operation::native().unwrap();
            let started = std::time::Instant::now();
            let mut session = network.begin(&pcm, "en", (0, 0), &operation).unwrap();
            let mut decoder_step_ms = Vec::new();
            let result = loop {
                let step_started = std::time::Instant::now();
                let result = network.step(&mut session, &operation).unwrap();
                decoder_step_ms.push(step_started.elapsed().as_secs_f64() * 1000.0);
                if let Some(result) = result {
                    break result;
                }
            };
            let elapsed = started.elapsed();
            eprintln!("Cohere Windows resident run {run}: {elapsed:?}");
            assert_eq!(session.tokens, expected);
            assert_eq!(result.text, reference["text"].as_str().unwrap());
            assert_eq!(result.raw_text, result.text);
            assert_eq!(result.token_count as usize, expected.len());
            eprintln!(
                "COHERE_REQUEST {}",
                serde_json::json!({
                    "pid": std::process::id(),
                    "run": run,
                    "samples": pcm.len(),
                    "sample_rate": 16000,
                    "seconds": elapsed.as_secs_f64(),
                    "decoder_calls": decoder_step_ms.len(),
                    "decoder_step_ms": decoder_step_ms,
                })
            );
            assert!(network.step(&mut session, &operation).is_err());
        }
        // Exercise every encoder subsampling residue, including a wholly masked tail row.
        // These crops check finite decoding; the full reference above owns text/token quality.
        for residue in 0..8 {
            let samples = 96_000 + residue * 160;
            assert_eq!((samples / 160) % 8, residue);
            let operation = Operation::native().unwrap();
            let result = network
                .transcribe(&pcm[..samples], "en", (0, 0), &operation)
                .unwrap();
            assert!(
                !result.text.trim().is_empty(),
                "empty Cohere result at frame residue {residue}"
            );
        }
        let operation = Operation::native().unwrap();
        let empty = network
            .transcribe(&[0.0; 159], "en", (3200, 3200), &operation)
            .unwrap();
        assert!(empty.text.is_empty());
        assert!(empty.raw_text.is_empty());
        assert_eq!(empty.token_count, 0);
        let operation = Operation::native().unwrap();
        operation.cancel();
        assert!(matches!(
            network.begin(&pcm, "en", (0, 0), &operation),
            Err(ChildError::Cancelled)
        ));
        use windows_sys::Win32::System::{
            ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX},
            Threading::GetCurrentProcess,
        };
        // This is lifetime peak process private commit, including brief peaks
        // between external samples; it is neither resident RAM nor GPU memory.
        let mut memory: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        let bytes = std::mem::size_of_val(&memory) as u32;
        memory.cb = bytes;
        assert_ne!(
            unsafe {
                GetProcessMemoryInfo(
                    GetCurrentProcess(),
                    (&mut memory as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                    bytes,
                )
            },
            0,
            "GetProcessMemoryInfo: {}",
            std::io::Error::last_os_error()
        );
        let limit = 6 * 1024 * 1024 * 1024_u64;
        eprintln!(
            "COHERE_MEMORY {}",
            serde_json::json!({
                "pid": std::process::id(),
                "current_bytes": memory.PrivateUsage,
                "lifetime_peak_bytes": memory.PeakPagefileUsage,
                "limit_bytes": limit,
            })
        );
        assert!(memory.PrivateUsage > 0 && memory.PeakPagefileUsage >= memory.PrivateUsage);
        assert!(
            memory.PeakPagefileUsage as u64 <= limit,
            "Cohere lifetime peak private commit exceeded {limit} bytes"
        );
    }
}
