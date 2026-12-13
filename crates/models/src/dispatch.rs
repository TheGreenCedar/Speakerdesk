use std::sync::atomic::{AtomicBool, Ordering};

use speakerdesk_core::error::ChildError;
use speakerdesk_core::ipc::{Request, Response};

use crate::{cohere, ctc, memory, redimnet, sortformer, whisper_lid};

#[cfg(target_os = "macos")]
use redimnet::coreml::Network as VoiceNetwork;
#[cfg(any(windows, target_os = "linux"))]
use redimnet::network_windows::Network as VoiceNetwork;

#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
macro_rules! load_network {
    ($runtime:expr, $network:ty, $model:expr) => {{
        let directory = $runtime.model_root.join($model);
        #[cfg(target_os = "macos")]
        {
            <$network>::load(&directory)
        }
        #[cfg(any(windows, target_os = "linux"))]
        {
            <$network>::load(&directory, &$runtime.backend)
        }
    }};
}

#[cfg(target_os = "macos")]
const RUNTIME_DEVICE: &str = "metal";
#[cfg(target_os = "linux")]
const RUNTIME_DEVICE: &str = "cpu";
#[cfg(windows)]
const RUNTIME_DEVICE: &str = "directml";

#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
pub struct Runtime {
    model_root: std::path::PathBuf,
    silero: Option<crate::silero::network::Network>,
    nemotron: Option<sortformer::network::Network>,
    cohere: Option<cohere::network::Network>,
    whisper: Option<whisper_lid::network::Network>,
    voice: Option<VoiceNetwork>,
    separation: Option<crate::mossformer2::network::Network>,
    three: Option<crate::mossformer2::network::ThreeNetwork>,
    separation_session: Option<(u64, crate::mossformer2::network::Session)>,
    transcription_session: Option<(u64, cohere::network::Session)>,
    vad_sessions: std::collections::HashMap<u64, crate::silero::session::Session>,
    diar_sessions: std::collections::HashMap<u64, sortformer::session::Session>,
    next_session: u64,
    // Drop native sessions and owned tensors before releasing private DLL search state.
    #[cfg(any(windows, target_os = "linux"))]
    backend: crate::onnx_runtime::Backend,
}

#[cfg(any(target_os = "macos", windows, target_os = "linux"))]
impl Runtime {
    // One checkpoint serves one-shot and cooperative decoding and supplied-text timing.
    fn speech(&mut self) -> Result<&mut cohere::network::Network, ChildError> {
        if self.cohere.is_none() {
            self.cohere = Some(load_network!(
                self,
                cohere::network::Network,
                cohere::MODEL_ID
            )?);
        }
        Ok(self.cohere.as_mut().expect("loaded above"))
    }

    fn load_voice(&self) -> Result<VoiceNetwork, ChildError> {
        let directory = self.model_root.join("redimnet2-b6");
        #[cfg(target_os = "macos")]
        {
            VoiceNetwork::load(&directory, redimnet::coreml::ComputePolicy::CpuAndGpu)
        }
        #[cfg(any(windows, target_os = "linux"))]
        {
            VoiceNetwork::load(&directory, &self.backend)
        }
    }

    pub fn new(model_root: std::path::PathBuf) -> Result<Self, ChildError> {
        #[cfg(target_os = "macos")]
        {
            crate::metallib::prepare(None)?;
            // Weights stay resident; released intermediate buffers need not stay cached.
            mlx_rs::memory::set_cache_limit(0).map_err(crate::weights::error)?;
        }
        #[cfg(any(windows, target_os = "linux"))]
        let backend = crate::onnx_runtime::Backend::new()?;
        Ok(Self {
            model_root,
            silero: None,
            nemotron: None,
            cohere: None,
            whisper: None,
            voice: None,
            separation: None,
            three: None,
            separation_session: None,
            transcription_session: None,
            vad_sessions: Default::default(),
            diar_sessions: Default::default(),
            next_session: 1,
            #[cfg(any(windows, target_os = "linux"))]
            backend,
        })
    }

    fn three(&mut self) -> Result<&mut crate::mossformer2::network::ThreeNetwork, ChildError> {
        if self.three.is_none() {
            self.three = Some(crate::mossformer2::network::ThreeNetwork::load_three(
                &self.model_root.join("mossformer2-3spk"),
            )?);
        }
        Ok(self.three.as_mut().expect("loaded above"))
    }

    /// A successful DirectML session says nothing about the separate trio backend.
    #[cfg(any(windows, target_os = "linux"))]
    pub fn trio_uses_vulkan(&self) -> bool {
        self.three
            .as_ref()
            .is_some_and(|network| network.uses_vulkan())
    }

    /// Active GPU paths for speech, decoding, tracking, recognition, pairs and trios.
    /// A failed GPU run drops its stage back to CPU independently.
    #[cfg(target_os = "linux")]
    pub fn vulkan_stages(&self) -> [bool; 6] {
        let speech = self.cohere.as_ref();
        [
            speech.is_some_and(cohere::network::Network::uses_vulkan),
            speech.is_some_and(cohere::network::Network::decoder_uses_vulkan),
            self.nemotron
                .as_ref()
                .is_some_and(sortformer::network::Network::uses_vulkan),
            self.voice.as_ref().is_some_and(VoiceNetwork::uses_vulkan),
            self.separation
                .as_ref()
                .is_some_and(|network| network.uses_vulkan()),
            self.trio_uses_vulkan(),
        ]
    }

    fn device(&self) -> &'static str {
        #[cfg(target_os = "linux")]
        if self.vulkan_stages().contains(&true) {
            return "vulkan+cpu";
        }
        RUNTIME_DEVICE
    }

    pub fn execute(
        &mut self,
        request: Request,
        cancel: &crate::operation::Operation,
    ) -> Result<Response, ChildError> {
        use speakerdesk_core::ipc::Handle;
        if cancel.load(Ordering::Acquire) {
            return Err(ChildError::Cancelled);
        }
        if let Request::SetupCheck { models } = &request {
            let mut reports = Vec::new();
            for model in models {
                let started = std::time::Instant::now();
                let pin = match model.as_str() {
                    "silero-speech" => {
                        if self.silero.is_none() {
                            self.silero =
                                Some(load_network!(self, crate::silero::network::Network, model)?);
                        }
                        crate::silero::WEIGHT_PIN.to_string()
                    }
                    "nemotron" => {
                        if self.nemotron.is_none() {
                            self.nemotron =
                                Some(load_network!(self, sortformer::network::Network, model)?);
                        }
                        sortformer::WEIGHT_PIN.to_string()
                    }
                    cohere::MODEL_ID => {
                        #[cfg(not(windows))]
                        self.speech()?;
                        // DirectML can accept a graph before compiling its dynamic
                        // shapes. Exercise the encoder (including both timing heads)
                        // and decoder before reporting a working installation.
                        #[cfg(windows)]
                        {
                            let network = self.speech()?;
                            let probe: Vec<f32> = (0..16000)
                                .map(|i| ((i * 67 % 310) as f32 - 155.) / 1024.)
                                .collect();
                            let mut session = network.begin(&probe, "en", (0, 0), cancel)?;
                            if network.step(&mut session, cancel)?.is_none() {
                                network.step(&mut session, cancel)?;
                            }
                        }
                        cohere::WEIGHT_PIN.to_string()
                    }
                    "whisper-language" => {
                        if self.whisper.is_none() {
                            self.whisper =
                                Some(load_network!(self, whisper_lid::network::Network, model)?);
                        }
                        whisper_lid::WEIGHT_PIN.to_string()
                    }
                    "redimnet2-b6" => {
                        if self.voice.is_none() {
                            let network = self.load_voice()?;
                            // Core ML can specialize on first prediction. Charge that to
                            // setup, before the short deadline for a user's first clip.
                            #[cfg(target_os = "macos")]
                            {
                                let probe: Vec<f32> = (0..redimnet::INPUT_SAMPLES)
                                    .map(|i| ((i * 67 % 310) as f32 - 155.) / 1024.)
                                    .collect();
                                network.embed(&probe, cancel)?;
                            }
                            self.voice = Some(network);
                        }
                        self.voice
                            .as_ref()
                            .expect("loaded above")
                            .identity()
                            .revision
                    }
                    "mossformer2-3spk" => {
                        self.three()?;
                        speakerdesk_core::separation::THREE_MODEL.into()
                    }
                    "mossformer2-16k" => {
                        if self.separation.is_none() {
                            self.separation = Some(load_network!(
                                self,
                                crate::mossformer2::network::Network,
                                model
                            )?);
                        }
                        speakerdesk_core::separation::MODEL.into()
                    }
                    _ => return Err(ChildError::Unimplemented),
                };
                if cancel.load(Ordering::Acquire) {
                    return Err(ChildError::Cancelled);
                }
                reports.push(speakerdesk_core::ipc::SetupModelReport {
                    model: pin,
                    ok: true,
                    timing_ms: started.elapsed().as_millis() as u64,
                });
            }
            return Ok(Response::Setup(reports));
        }
        match request {
            Request::PrepareSeparation | Request::PrepareThreeVoices => {
                #[cfg(any(windows, target_os = "linux"))]
                use crate::onnx_runtime::error as model_error;
                #[cfg(target_os = "macos")]
                use crate::weights::error as model_error;
                let triple = matches!(request, Request::PrepareThreeVoices);
                #[cfg(any(windows, target_os = "linux"))]
                if !triple {
                    return Err(ChildError::failed(
                        if cfg!(windows) {
                            "Windows separation requires downloaded prebuilt artifacts"
                        } else {
                            "Linux separation requires downloaded prebuilt artifacts"
                        },
                        false,
                    ));
                }
                let (id, file) = if triple {
                    ("mossformer2-3spk", "three.safetensors")
                } else {
                    ("mossformer2-16k", "model.safetensors")
                };
                let directory = self.model_root.join(".staging").join(id);
                // The parent owns this private staging directory; never follow an old partial link.
                let output = directory.join(format!("{file}.part"));
                match std::fs::symlink_metadata(&output) {
                    Ok(meta) if !meta.is_file() || meta.is_symlink() => {
                        return Err(model_error("Model staging output is not a regular file"));
                    }
                    Ok(_) => std::fs::remove_file(&output).map_err(model_error)?,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(model_error(error)),
                }
                if triple {
                    crate::mossformer2::prepare::convert_three_cancellable(
                        &directory, &output, cancel,
                    )?;
                }
                #[cfg(target_os = "macos")]
                if !triple {
                    crate::mossformer2::prepare::convert_cancellable(&directory, &output, cancel)?;
                }
                if cancel.load(Ordering::Acquire) {
                    return Err(ChildError::Cancelled);
                }
                std::fs::rename(output, directory.join(file)).map_err(model_error)?;
                Ok(Response::Ack)
            }
            Request::Hello { .. } => Ok(Response::Ready {
                build_id: env!("CARGO_PKG_VERSION").into(),
                device: self.device().into(),
                models: [
                    self.silero
                        .as_ref()
                        .map(|_| crate::silero::WEIGHT_PIN.into()),
                    self.nemotron
                        .as_ref()
                        .map(|_| sortformer::WEIGHT_PIN.into()),
                    self.cohere.as_ref().map(|_| cohere::WEIGHT_PIN.into()),
                    self.whisper
                        .as_ref()
                        .map(|_| whisper_lid::WEIGHT_PIN.into()),
                    self.voice
                        .as_ref()
                        .map(|network| network.identity().revision),
                    self.three
                        .as_ref()
                        .map(|_| speakerdesk_core::separation::THREE_MODEL.into()),
                    self.separation
                        .as_ref()
                        .map(|_| speakerdesk_core::separation::MODEL.into()),
                ]
                .into_iter()
                .flatten()
                .collect(),
            }),
            Request::VadOpen { conditioning } => {
                let session = crate::silero::session::Session::new(conditioning)?;
                if self.silero.is_none() {
                    self.silero = Some(load_network!(
                        self,
                        crate::silero::network::Network,
                        "silero-speech"
                    )?);
                }
                let id = self.next_session;
                self.next_session = id
                    .checked_add(1)
                    .ok_or_else(|| ChildError::failed("model session id exhausted", false))?;
                self.vad_sessions.insert(id, session);
                Ok(Response::Handle(Handle {
                    generation: 0,
                    session: id,
                }))
            }
            Request::VadFeed { handle, pcm, last } => {
                if handle.generation != 0 {
                    return Err(ChildError::failed("invalid child generation", false));
                }
                let session = self
                    .vad_sessions
                    .get_mut(&handle.session)
                    .ok_or_else(|| ChildError::failed("unknown Silero session", false))?;
                session
                    .feed(
                        self.silero.as_mut().expect("loaded before open"),
                        &pcm,
                        last,
                        cancel,
                    )
                    .map(Response::Vad)
            }
            Request::VadClose { handle } => {
                if handle.generation != 0 {
                    return Err(ChildError::failed("invalid child generation", false));
                }
                self.vad_sessions.remove(&handle.session);
                Ok(Response::Ack)
            }
            Request::DiarOpen { preset } => {
                if self.nemotron.is_none() {
                    self.nemotron = Some(load_network!(
                        self,
                        sortformer::network::Network,
                        "nemotron"
                    )?);
                }
                let session = sortformer::session::Session::new(preset)?;
                let id = self.next_session;
                self.next_session = id
                    .checked_add(1)
                    .ok_or_else(|| ChildError::failed("model session id exhausted", false))?;
                self.diar_sessions.insert(id, session);
                Ok(Response::Handle(Handle {
                    generation: 0,
                    session: id,
                }))
            }
            Request::DiarFeed { handle, pcm, last } => {
                if handle.generation != 0 {
                    return Err(ChildError::failed("invalid child generation", false));
                }
                let session = self
                    .diar_sessions
                    .get_mut(&handle.session)
                    .ok_or_else(|| ChildError::failed("unknown Nemotron session", false))?;
                let result = session.feed(
                    self.nemotron.as_mut().expect("loaded before open"),
                    &pcm,
                    last,
                    cancel,
                );
                if result.is_err() {
                    self.diar_sessions.remove(&handle.session);
                }
                result.map(Response::Diar)
            }
            Request::DiarClose { handle } => {
                if handle.generation != 0 {
                    return Err(ChildError::failed("invalid child generation", false));
                }
                self.diar_sessions.remove(&handle.session);
                Ok(Response::Ack)
            }
            Request::Transcribe {
                pcm,
                language,
                padding,
            } => self
                .speech()?
                .transcribe(&pcm, &language, padding, cancel)
                .map(Response::Text),
            Request::AlignText { pcm, text } => self
                .speech()?
                .align(&pcm, &text, cancel)
                .map(Response::TimedText),
            Request::LanguageProbe { pcm } => {
                if self.whisper.is_none() {
                    self.whisper = Some(load_network!(
                        self,
                        whisper_lid::network::Network,
                        "whisper-language"
                    )?);
                }
                self.whisper
                    .as_mut()
                    .expect("loaded above")
                    .probe(&pcm, cancel)
                    .map(Response::Probe)
            }
            Request::EmbedVoice { pcm } => {
                if self.voice.is_none() {
                    self.voice = Some(self.load_voice()?);
                }
                let network = self.voice.as_mut().expect("loaded above");
                Ok(Response::Embedding(speakerdesk_core::ipc::VoiceEmbedding {
                    model: network.identity(),
                    clip: network.embed(&pcm, cancel)?,
                }))
            }
            Request::SeparateOpen { pcm } => {
                if self.separation_session.is_some() {
                    return Err(ChildError::failed("separation session already open", false));
                }
                if self.separation.is_none() {
                    self.separation = Some(load_network!(
                        self,
                        crate::mossformer2::network::Network,
                        "mossformer2-16k"
                    )?);
                }
                let session = self
                    .separation
                    .as_mut()
                    .expect("loaded")
                    .begin(&pcm, cancel)?;
                let id = self.next_session;
                self.next_session = id
                    .checked_add(1)
                    .ok_or_else(|| ChildError::failed("model session id exhausted", false))?;
                self.separation_session = Some((id, session));
                Ok(Response::Handle(Handle {
                    generation: 0,
                    session: id,
                }))
            }
            Request::SeparateStep { handle } => {
                if handle.generation != 0 {
                    return Err(ChildError::failed("invalid child generation", false));
                }
                let (id, mut session) = self
                    .separation_session
                    .take()
                    .ok_or_else(|| ChildError::failed("unknown separation session", false))?;
                if id != handle.session {
                    self.separation_session = Some((id, session));
                    return Err(ChildError::failed("unknown separation session", false));
                }
                let result = self
                    .separation
                    .as_mut()
                    .expect("loaded")
                    .step(&mut session, cancel)?;
                if result.is_none() {
                    self.separation_session = Some((id, session));
                }
                Ok(Response::SeparationProgress(result.map(|channels| {
                    speakerdesk_core::ipc::SeparatedAudio {
                        model: speakerdesk_core::separation::MODEL.into(),
                        channels,
                    }
                })))
            }
            Request::SeparateClose { handle } => {
                if handle.generation != 0 {
                    return Err(ChildError::failed("invalid child generation", false));
                }
                if self
                    .separation_session
                    .as_ref()
                    .is_some_and(|(id, _)| *id == handle.session)
                {
                    self.separation_session = None;
                }
                Ok(Response::Ack)
            }
            Request::TranscribeOpen {
                pcm,
                language,
                padding,
            } => {
                if self.transcription_session.is_some() {
                    return Err(ChildError::failed(
                        "transcription session already open",
                        false,
                    ));
                }
                let session = self.speech()?.begin(&pcm, &language, padding, cancel)?;
                let id = self.next_session;
                self.next_session = id
                    .checked_add(1)
                    .ok_or_else(|| ChildError::failed("model session id exhausted", false))?;
                self.transcription_session = Some((id, session));
                Ok(Response::Handle(Handle {
                    generation: 0,
                    session: id,
                }))
            }
            Request::TranscribeStep { handle } => {
                if handle.generation != 0 {
                    return Err(ChildError::failed("invalid child generation", false));
                }
                let (id, mut session) = self
                    .transcription_session
                    .take()
                    .ok_or_else(|| ChildError::failed("unknown transcription session", false))?;
                if id != handle.session {
                    self.transcription_session = Some((id, session));
                    return Err(ChildError::failed("unknown transcription session", false));
                }
                let result = self
                    .cohere
                    .as_mut()
                    .expect("loaded")
                    .step(&mut session, cancel)?;
                if result.is_none() {
                    self.transcription_session = Some((id, session));
                }
                Ok(Response::TranscriptionProgress(result))
            }
            Request::TranscribeClose { handle } => {
                if handle.generation != 0 {
                    return Err(ChildError::failed("invalid child generation", false));
                }
                if self
                    .transcription_session
                    .as_ref()
                    .is_some_and(|(id, _)| *id == handle.session)
                {
                    self.transcription_session = None;
                }
                Ok(Response::Ack)
            }
            Request::SeparateThree { pcm } => {
                if self.separation_session.is_some()
                    || pcm.is_empty()
                    || pcm.len() > speakerdesk_core::separation::MAX_SAMPLES
                    || !pcm.iter().all(|v| v.is_finite())
                {
                    return Err(ChildError::failed("Invalid three-voice request", false));
                }
                let channels = self.three()?.separate_three(&pcm, cancel)?;
                Ok(Response::SeparatedThree(
                    speakerdesk_core::ipc::SeparatedAudio {
                        model: speakerdesk_core::separation::THREE_MODEL.into(),
                        channels,
                    },
                ))
            }
            Request::Separate { pcm } => {
                if self.separation_session.is_some() {
                    return Err(ChildError::failed("separation session already open", false));
                }
                if self.separation.is_none() {
                    self.separation = Some(load_network!(
                        self,
                        crate::mossformer2::network::Network,
                        "mossformer2-16k"
                    )?);
                }
                let channels = self
                    .separation
                    .as_mut()
                    .expect("loaded above")
                    .separate(&pcm, cancel)?;
                Ok(Response::Separated(speakerdesk_core::ipc::SeparatedAudio {
                    model: speakerdesk_core::separation::MODEL.into(),
                    channels,
                }))
            }
            other => dispatch(other, cancel),
        }
    }
}

pub fn device_name() -> String {
    // Model implementations must establish readiness before advertising a backend.
    "unavailable".to_string()
}

pub fn dispatch(request: Request, cancel: &AtomicBool) -> Result<Response, ChildError> {
    if cancel.load(Ordering::Relaxed)
        && !matches!(
            request,
            Request::Cancel { .. } | Request::Shutdown | Request::Hello { .. }
        )
    {
        return Err(ChildError::Cancelled);
    }
    match request {
        Request::Hello { build_id } => Ok(Response::Ready {
            build_id,
            device: device_name(),
            models: Vec::new(),
        }),
        Request::VadOpen { .. } | Request::VadFeed { .. } | Request::VadClose { .. } => {
            Err(ChildError::Unimplemented)
        }
        Request::DiarOpen { preset } => sortformer::diar_open(preset).map(Response::Handle),
        Request::DiarFeed { handle, pcm, last } => {
            sortformer::diar_feed(handle, &pcm, last).map(Response::Diar)
        }
        Request::DiarClose { handle } => sortformer::diar_close(handle).map(|()| Response::Ack),
        Request::LanguageProbe { pcm } => whisper_lid::language_probe(&pcm).map(Response::Probe),
        Request::Transcribe {
            pcm,
            language,
            padding,
        } => cohere::transcribe(&pcm, &language, padding).map(Response::Text),
        Request::CtcScores { pcm, token_ids } => {
            ctc::ctc_scores(&pcm, &token_ids).map(Response::Ctc)
        }
        Request::EmbedVoice { pcm } => redimnet::embed_voice(&pcm).map(Response::Embedding),
        Request::SetupCheck { .. }
        | Request::AlignText { .. }
        | Request::PrepareAlignment
        | Request::PrepareSeparation
        | Request::PrepareThreeVoices
        | Request::SeparateThree { .. }
        | Request::Separate { .. }
        | Request::SeparateOpen { .. }
        | Request::SeparateStep { .. }
        | Request::SeparateClose { .. }
        | Request::TranscribeOpen { .. }
        | Request::TranscribeStep { .. }
        | Request::TranscribeClose { .. } => Err(ChildError::Unimplemented),
        Request::Metrics => memory::metrics().map(Response::Metrics),
        Request::Cancel { .. } | Request::Shutdown => Ok(Response::Ack),
    }
}
