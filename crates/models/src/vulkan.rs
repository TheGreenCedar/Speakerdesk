//! Linux Vulkan acceleration for pinned speech, speaker and voice graphs.
use super::*;
use onnx_rs::ast::{OpType, OperatorSetId, TensorProto};
use ort::{
    operator::{
        BoxedKernel, ComputeContext, KernelContext, Operator, OperatorDomain, OperatorInput,
        OperatorOutput,
    },
    value::{TensorElementType, TensorValueType},
};
use std::{collections::HashMap, sync::Arc};
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

pub(super) const GENERATED: &str = "encoder-vulkan.onnx";
const DOMAIN: &str = "speakerdesk";
const OP: &str = "VulkanNano4";
const SPEAKERS: &str = "speaker tracking";

// Only replace the admitted symmetric block-32 projections. Keep external
// tensors, attention, normalization and both timing heads on their original edges.
fn transform(bytes: &[u8]) -> Result<Vec<u8>, ChildError> {
    let expected = match format!("{:x}", Sha256::digest(bytes)).as_str() {
        "785079b9d128be0c60875457f9d532d54a3877f9872a508618951c5806341030" => 243,
        "4cfefda868de8c21a6dc61f1b02866fa9a6a2a6adc665f3fa2ed7d7d4aae2a87" => 45,
        _ => return Err(error("Unsupported Vulkan speech graph")),
    };
    let mut model = onnx_rs::parse(bytes).map_err(error)?;
    let graph = model
        .graph
        .as_mut()
        .ok_or_else(|| error("Missing speech graph"))?;
    let mut count = 0;
    for node in &mut graph.node {
        if node.domain == "com.microsoft" && node.op_type == OpType::Custom("MatMulNBits") {
            node.domain = DOMAIN;
            node.op_type = OpType::Custom(OP);
            node.attribute.clear();
            count += 1;
        }
    }
    if count != expected {
        return Err(error("Missing Nano projections"));
    }
    model.opset_import.push(OperatorSetId {
        domain: DOMAIN,
        version: 1,
    });
    Ok(onnx_rs::encode(&model))
}

#[path = "nemotron.rs"]
mod nemotron;

#[path = "redimnet/gpu.rs"]
mod voice;

pub(super) fn recognition(
    backend: &Backend,
    admission: &ModelAdmission,
    reference: &mut Session,
) -> Result<Session, ChildError> {
    let path = admission.directory();
    select_checked(
        "voice recognition",
        |adapter| voice::load(&backend.environment, path, adapter),
        |gpu| compatible_voices(reference, gpu),
    )
}

// A saved profile identifies a vector space. Test that the selected adapter
// reproduces it before the first real clip. Never persist either probe.
fn compatible_voices(reference: &mut Session, gpu: &mut Session) -> Result<(), ChildError> {
    use crate::redimnet::{INPUT_SAMPLES, network_windows::DIMENSION};
    use speakerdesk_core::voice::{caller_may_reuse_identity, normalized};
    for pitch in [121., 233.] {
        let signal: Vec<f32> = (0..INPUT_SAMPLES)
            .map(|i| {
                let phase = std::f32::consts::TAU * (i as f32 / 16000.);
                let base = pitch * phase + (3. * phase).sin();
                (base.sin() + 0.3 * (3. * base).sin() + 0.2 * (5. * base).sin())
                    * (0.2 + 0.1 * (2. * phase).sin())
            })
            .collect();
        let input = ort::value::Tensor::from_array(([1, INPUT_SAMPLES], signal)).map_err(error)?;
        let run = |session: &mut Session| {
            let out = session.run(ort::inputs!["audio"=>&input]).map_err(error)?;
            let embedding = out
                .get("embedding")
                .ok_or_else(|| error("Missing voice embedding"))?;
            let (shape, values) = embedding.try_extract_tensor::<f32>().map_err(error)?;
            if shape[..] != [1, DIMENSION as i64] {
                return Err(error("Invalid probe embedding shape"));
            }
            normalized(
                &values.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
                DIMENSION,
            )
            .map_err(error)
        };
        let cosine = run(reference)?
            .iter()
            .zip(run(gpu)?)
            .map(|(x, y)| x * y)
            .sum();
        if !caller_may_reuse_identity(cosine) {
            return Err(error("GPU embedding does not match the saved voice model"));
        }
    }
    Ok(())
}

pub(super) fn speakers(
    env: &Environment,
    admission: &ModelAdmission,
) -> Result<Session, ChildError> {
    select(SPEAKERS, |adapter| {
        let bytes = fs::read(admission.directory().join("nemotron.onnx")).map_err(error)?;
        let builder = Session::builder(env)
            .map_err(error)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(error)?
            .with_intra_threads(4)
            .map_err(error)?
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(error)?;
        nemotron::load(builder, &bytes, adapter)
    })
}

pub(super) fn load(
    env: &Environment,
    admission: &ModelAdmission,
    name: &str,
) -> Result<Session, ChildError> {
    select(name, |adapter| speech(env, admission, adapter, name))
}

fn select(
    name: &str,
    build: impl Fn(&wgpu::Adapter) -> Result<Session, ChildError>,
) -> Result<Session, ChildError> {
    select_checked(name, build, |session| known(session, name).map_err(error))
}

fn select_checked(
    name: &str,
    build: impl Fn(&wgpu::Adapter) -> Result<Session, ChildError>,
    mut verify: impl FnMut(&mut Session) -> Result<(), ChildError>,
) -> Result<Session, ChildError> {
    use wgpu::DeviceType;
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let mut adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
    adapters.sort_by_key(|a| match a.get_info().device_type {
        DeviceType::DiscreteGpu => 0,
        DeviceType::IntegratedGpu => 1,
        _ => 2,
    });
    // A driver can enumerate successfully but still fail the model workload.
    for adapter in adapters {
        let info = adapter.get_info();
        if info.device_type == DeviceType::Cpu
            || !adapter
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        {
            continue;
        }
        match build(&adapter).and_then(|mut s| {
            verify(&mut s)?;
            Ok(s)
        }) {
            Ok(s) => {
                eprintln!("Using Vulkan {name} on {}", info.name);
                return Ok(s);
            }
            Err(cause) => eprintln!("Vulkan {name} unavailable on {}: {cause}", info.name),
        }
    }
    Err(error("No compatible hardware Vulkan adapter"))
}

// Known outputs of the admitted CPU graphs on deterministic synthetic input.
// Check through the complete ONNX graph before handing a device any real speech.
fn known(session: &mut Session, name: &str) -> ort::Result<()> {
    let nemotron = name == SPEAKERS;
    let decoder = name == crate::cohere::network::DECODER;
    use ort::value::Tensor;
    let rows = if nemotron { 104usize } else { 73usize };
    let signal = |n| {
        (0..n)
            .map(|i| ((i * 67) % 310) as f32 / 100. - 1.55)
            .collect::<Vec<_>>()
    };
    let features = Tensor::from_array(([1, rows, 128], signal(rows * 128)))?;
    let output = if nemotron {
        let cache = Tensor::from_array(([1, 19, 512], signal(19 * 512)))?;
        let fifo = Tensor::from_array(([1, 41, 512], signal(41 * 512)))?;
        let valid = Tensor::from_array(([1usize], vec![80i64]))?;
        session.run(
            ort::inputs!["features" => features,"cache" => cache,"fifo" => fifo,"valid_frames" => valid],
        )?
    } else {
        if decoder {
            let mut inputs = vec![
                (
                    "input_ids".to_owned(),
                    ort::session::SessionInputValue::from(Tensor::from_array((
                        [1, 6],
                        vec![13764i64, 7, 4, 5, 221, 62],
                    ))?),
                ),
                (
                    "encoder_hidden_states".to_owned(),
                    Tensor::from_array(([1, 10, 1024], vec![0f32; 10240]))?.into(),
                ),
            ];
            for (key, heads) in crate::cohere::network::cache_names() {
                inputs.push((
                    format!("past_key_values.{key}"),
                    Tensor::from_array(([1, heads, 0, 128], Vec::<f32>::new()))?.into(),
                ));
            }
            session.run(inputs)?
        } else {
            session.run(ort::inputs!["input_features"=>features])?
        }
    };
    let output_name = if nemotron {
        "high"
    } else if decoder {
        "logits"
    } else {
        "last_hidden_state"
    };
    let (_, x) = output[output_name].try_extract_tensor::<f32>()?;
    let (length, tolerance, expected) = if nemotron {
        (
            4672,
            0.000002,
            [
                (0, 0.00012800097),
                (536, 0.000054359436),
                (1744, 0.00005555153),
                (2136, 0.00004056096),
                (2696, 0.000031232834),
                (3432, 0.000040084124),
                (4096, 0.000024020672),
                (4456, 0.000008404255),
            ],
        )
    } else if decoder {
        (
            16384,
            0.01,
            [
                (216, -4.6263905),
                (1170, 2.7155662),
                (2214, -11.372581),
                (3326, 1.9944183),
                (5972, -7.457857),
                (7735, 2.392152),
                (8993, -13.53816),
                (10001, -5.1726723),
            ],
        )
    } else {
        (
            10240,
            0.005,
            [
                (216, 0.021691611),
                (1170, -0.7280967),
                (2214, 0.03004382),
                (3326, 0.014105083),
                (5972, -0.0069066854),
                (7735, -0.073804855),
                (8993, 0.1227912),
                (10001, -0.08566719),
            ],
        )
    };
    if x.len() != length
        || x.iter().any(|v| !v.is_finite())
        || expected
            .into_iter()
            .any(|(i, y)| (x[i] - y).abs() > tolerance)
    {
        return Err(ort::Error::new(
            "GPU inference failed its numerical self-test",
        ));
    }
    Ok(())
}

fn speech(
    env: &Environment,
    admission: &ModelAdmission,
    adapter: &wgpu::Adapter,
    name: &str,
) -> Result<Session, ChildError> {
    use std::io::Write;
    // Includes the 4,096-wide subsampled input and the decoder vocabulary.
    let gpu = Arc::new(Gpu::new(adapter, 8 * 1024 * 1024, COHERE_LIMITS)?);
    let device = &gpu.device;
    let shader = device.create_shader_module(wgpu::include_wgsl!("projection.wgsl"));
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(OP),
        layout: None,
        module: &shader,
        entry_point: Some("project"),
        compilation_options: Default::default(),
        cache: None,
    });
    gpu.check().map_err(error)?;
    let graph =
        transform(&fs::read(admission.directory().join(format!("{name}.onnx"))).map_err(error)?)?;
    let domain = OperatorDomain::new(DOMAIN)
        .map_err(error)?
        .add(Projection(gpu.clone(), pipeline))
        .map_err(error)?;
    let generated = admission.directory().join(GENERATED);
    fs::File::create_new(&generated)
        .and_then(|mut f| f.write_all(&graph))
        .map_err(error)?;
    let result = Session::builder(env)
        .map_err(error)?
        .with_operators(domain)
        .map_err(error)?
        .with_intra_threads(4)
        .map_err(error)?
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .map_err(error)?
        .commit_from_file(&generated)
        .map_err(error);
    let _ = fs::remove_file(generated);
    gpu.check().map_err(error)?;
    result
}

// Request only the compute resources used by each shader. An adapter can
// accelerate speech even if speaker tracking exceeds its binding limit.
const COHERE_LIMITS: wgpu::Limits = wgpu::Limits {
    max_storage_buffers_per_shader_stage: 5,
    max_compute_workgroup_size_x: 8,
    max_compute_workgroup_size_y: 8,
    max_compute_workgroup_size_z: 1,
    max_compute_invocations_per_workgroup: 64,
    max_compute_workgroup_storage_size: 4096,
    ..wgpu::Limits::downlevel_defaults()
};
const NEMOTRON_LIMITS: wgpu::Limits = wgpu::Limits {
    max_storage_buffers_per_shader_stage: 6,
    max_compute_workgroup_size_x: 256,
    max_compute_workgroup_size_y: 1,
    max_compute_workgroup_size_z: 1,
    max_compute_invocations_per_workgroup: 256,
    ..wgpu::Limits::downlevel_defaults()
};

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    input: Buffer,
    output: Buffer,
    params: Buffer,
    readback: Buffer,
    failed: Arc<AtomicBool>,
}
impl Gpu {
    fn new(adapter: &wgpu::Adapter, bytes: u64, limits: wgpu::Limits) -> Result<Self, ChildError> {
        if !limits.check_limits(&adapter.limits()) {
            return Err(error("Vulkan adapter lacks the required compute limits"));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(error)?;
        // Send driver errors to the normal ORT error boundary. Wgpu's default
        // handler panics, which would abort inside an ONNX callback.
        let failed = Arc::new(AtomicBool::new(false));
        let lost = failed.clone();
        device.set_device_lost_callback(move |_, _| lost.store(true, Ordering::Release));
        let invalid = failed.clone();
        device.on_uncaptured_error(Arc::new(move |_: wgpu::Error| {
            invalid.store(true, Ordering::Release)
        }));
        let allocate = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        // The ONNX graph executes serially, sharing one set of buffers.
        let input = allocate(bytes, Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC);
        let output = allocate(bytes, Usage::STORAGE | Usage::COPY_SRC);
        let params = allocate(16, Usage::UNIFORM | Usage::COPY_DST);
        let readback = allocate(bytes, Usage::MAP_READ | Usage::COPY_DST);
        let gpu = Self {
            device,
            queue,

            input,
            output,
            params,
            readback,
            failed,
        };
        gpu.check().map_err(error)?;
        Ok(gpu)
    }
    fn check(&self) -> ort::Result<()> {
        if self.failed.load(Ordering::Acquire) {
            return Err(ort::Error::new("Vulkan device or resource unavailable"));
        }
        Ok(())
    }
    fn upload(&self, contents: &[u8]) -> Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: Usage::STORAGE,
            })
    }
    fn compute(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bind: &wgpu::BindGroup,
        input: &[f32],
        output: &mut [f32],
        sizes: [u32; 4],
    ) -> ort::Result<()> {
        self.check()?;
        let x = bytemuck::cast_slice(input);
        let out = bytemuck::cast_slice_mut::<f32, u8>(output);
        let bytes = out.len() as u64;
        if x.len() as u64 > self.input.size() || bytes > self.output.size() || bytes == 0 {
            return Err(ort::Error::new("Unexpected activation size"));
        }
        self.queue.write_buffer(&self.input, 0, x);
        self.queue
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&sizes));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[]);
            if sizes[0] == 1 {
                pass.dispatch_workgroups(sizes[1] / 4, 1, 1);
            } else {
                pass.dispatch_workgroups(sizes[1] / 32, sizes[0].div_ceil(32), 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.readback, 0, bytes);
        self.queue.submit([encoder.finish()]);
        self.read(bytes, out)
    }
    fn read(&self, bytes: u64, out: &mut [u8]) -> ort::Result<()> {
        let read = self.readback.slice(..bytes);
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        read.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|e| ort::Error::new(e.to_string()))?;
        receive
            .try_recv()
            .map_err(|e| ort::Error::new(e.to_string()))?
            .map_err(|e| ort::Error::new(e.to_string()))?;
        out.copy_from_slice(&read.get_mapped_range());
        self.readback.unmap();
        self.check()
    }
}

struct Projection(Arc<Gpu>, wgpu::ComputePipeline);
impl Operator for Projection {
    type Kernel<'a> = BoxedKernel<'a>;
    fn name(&self) -> &str {
        OP
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        use TensorElementType::{Float32, Uint8};
        [Float32, Uint8, Float32].map(OperatorInput::required)
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    // Nano has dynamic audio and cache lengths. Static ORT shape inference
    // turns their symbolic dimensions into literal -1 values. Set the full
    // output shape from the actual input in the kernel instead.
    fn create_kernel<'a>(&self, ctx: &KernelContext<'a>) -> ort::Result<Self::Kernel<'a>> {
        let gpu = self.0.clone();
        let pipeline = self.1.clone();
        gpu.check()?;
        let q = ctx.constant_input::<TensorValueType<u8>>(1)?;
        let scale = ctx.constant_input::<TensorValueType<f32>>(2)?;

        let (shape, q) = q.try_extract_tensor::<u8>()?;
        let n = shape[0] as usize;
        let k = shape[1] as usize * 32;
        let (_, scale) = scale.try_extract_tensor::<f32>()?;

        if !n.is_multiple_of(32)
            || !k.is_multiple_of(64)
            || scale.len() != n * k / 32
            || q.len() != n * k / 2
        {
            return Err(ort::Error::new("Incorrect projection dimensions"));
        }
        let q = gpu.upload(q);
        let scale = gpu.upload(bytemuck::cast_slice(scale));

        gpu.check()?;
        let buffers = [&gpu.input, &q, &scale, &gpu.output, &gpu.params];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Box::new(move |ctx: &ComputeContext| {
            let input = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("Missing input"))?;
            let (shape, data) = input.try_extract_tensor::<f32>()?;
            let mut shape = shape.to_vec();
            let last = shape
                .last_mut()
                .ok_or_else(|| ort::Error::new("Missing feature dimension"))?;
            if *last != k as i64 {
                return Err(ort::Error::new("Incorrect feature count"));
            }
            *last = n as i64;
            let mut output = ctx
                .output(0, shape)?
                .ok_or_else(|| ort::Error::new("Missing output"))?;
            let (_, out) = output.try_extract_tensor_mut::<f32>()?;
            if data.is_empty() {
                return Ok(());
            }
            gpu.compute(
                &pipeline,
                &bind,
                data,
                out,
                [(data.len() / k) as u32, n as u32, k as u32, 0],
            )
        }))
    }
}

#[cfg(test)]
#[test]
fn five_storage_buffers_support_speech_but_not_speaker_tracking() {
    let mut adapter = wgpu::Limits::downlevel_defaults();
    adapter.max_storage_buffers_per_shader_stage = 5;
    assert!(COHERE_LIMITS.check_limits(&adapter));
    assert!(!NEMOTRON_LIMITS.check_limits(&adapter));
    adapter.max_storage_buffers_per_shader_stage = 6;
    assert!(NEMOTRON_LIMITS.check_limits(&adapter));
    adapter.max_storage_buffers_per_shader_stage = 4;
    assert!(!COHERE_LIMITS.check_limits(&adapter));
}
