//! ReDimNet2 B6 runs the 24 residual convolution pairs on Vulkan. The
//! frontend, temporal blocks and pooling stay in the pinned ONNX graph.
//! Selection requires matching two unoptimized reference embeddings.
use super::*;
use onnx_rs::ast::Node;
use std::io::Write;

const STEM: &str = "graph.backbone.graph.stage";
// (first node, residual pairs, channels) for exactly ARTIFACT_SHA256.
// Each pair spans Conv, Conv, ReLU, BN, Conv, Conv, BN, Add, ReLU.
const GROUPS: [(usize, usize, usize); 6] = [
    (176, 3, 192),
    (468, 4, 256),
    (768, 5, 256),
    (1077, 5, 256),
    (1382, 4, 192),
    (1681, 3, 256),
];
pub(super) fn load(
    env: &Environment,
    directory: &Path,
    adapter: &wgpu::Adapter,
) -> Result<Session, ChildError> {
    let bytes = std::fs::read(directory.join("redimnet.onnx")).map_err(error)?;
    if format!("{:x}", Sha256::digest(&bytes)) != crate::redimnet::network_windows::ARTIFACT_SHA256
    {
        return Err(error("wrong voice graph"));
    }
    let mut model = onnx_rs::parse(&bytes).map_err(error)?;
    let graph = model.graph.as_mut().ok_or_else(|| error("missing graph"))?;
    let data = std::fs::read(directory.join("redimnet.weights")).map_err(error)?;
    // The waveform preparer fixes the time axis. Reject larger tensors
    // before enqueueing any work on a shared scratch buffer.
    let max = 64u64 * 1024 * 1024;
    let gpu = Arc::new(Gpu::new(adapter, max, wgpu::Limits::downlevel_defaults())?);
    let depth = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: max,
        usage: Usage::STORAGE,
        mapped_at_creation: false,
    });
    let module = gpu
        .device
        .create_shader_module(wgpu::include_wgsl!("gpu.wgsl"));
    let pipe = |entry| {
        gpu.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
    };
    let spatial = pipe("spatial");
    let point = pipe("point");
    gpu.check().map_err(error)?;
    let mut domain = OperatorDomain::new(DOMAIN).map_err(error)?;
    let names = ["Voice0", "Voice1", "Voice2", "Voice3", "Voice4", "Voice5"];
    let tensors = graph
        .initializer
        .iter()
        .map(|t| (t.name(), t))
        .collect::<HashMap<_, _>>();
    // Splice from the end to preserve all earlier node offsets. The CPU
    // provider expands trained half weights into float32 for the arithmetic.
    for (idx, (start, count, width)) in GROUPS.into_iter().enumerate().rev() {
        let mut weights = Vec::new();
        for group in 0..count {
            let prefix = format!("{STEM}{idx}.{}.conv_block.", group + 3);
            for layer in 1..=2 {
                let row = pack(&tensors, &data, &prefix, layer, width)?;
                weights.push(gpu.upload(bytemuck::cast_slice(&row)));
            }
        }
        let end = start + 9 * count;
        let input = graph.node[start].input[0];
        let output = graph.node[end - 1].output.clone();
        use onnx_rs::ast::{Attribute, AttributeType};
        let from = ["VIn0", "VIn1", "VIn2", "VIn3", "VIn4", "VIn5"][idx];
        let to = ["VOut0", "VOut1", "VOut2", "VOut3", "VOut4", "VOut5"][idx];
        let cast = |src, dest, i| Node {
            op_type: OpType::Cast,
            input: vec![src],
            output: dest,
            attribute: vec![Attribute {
                name: "to",
                r#type: AttributeType::Int,
                i,
                ..Default::default()
            }],
            ..Default::default()
        };
        graph.node.splice(
            start..end,
            [
                cast(input, vec![from], 1),
                Node {
                    op_type: OpType::Custom(names[idx]),
                    domain: DOMAIN,
                    input: vec![from],
                    output: vec![to],
                    ..Default::default()
                },
                cast(to, output, 10),
            ],
        );
        domain = domain
            .add(Voice {
                gpu: gpu.clone(),
                name: names[idx],
                width,
                weights,
                depth: depth.clone(),
                spatial: spatial.clone(),
                point: point.clone(),
            })
            .map_err(error)?;
    }
    let used: std::collections::HashSet<_> = graph
        .node
        .iter()
        .flat_map(|n| n.input.iter().copied())
        .collect();
    graph.initializer.retain(|v| used.contains(v.name()));
    model.opset_import.push(OperatorSetId {
        domain: DOMAIN,
        version: 1,
    });
    let mut session = Session::builder(env)
        .map_err(error)?
        .with_optimization_level(GraphOptimizationLevel::Disable)
        .map_err(error)?
        .with_intra_threads(4)
        .map_err(error)?
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .map_err(error)?
        .with_operators(domain)
        .map_err(error)?;
    let file = directory.join("voice-vulkan.onnx");
    let mut generated = fs::File::create_new(&file).map_err(error)?;
    let result = generated
        .write_all(&onnx_rs::encode(&model))
        .map_err(error)
        .and_then(|_| session.commit_from_file(&file).map_err(error));
    let _ = fs::remove_file(file);
    gpu.check().map_err(error)?;
    result
}

// One buffer per convolution. Store depthwise 3x3 taps, pointwise
// projection, pointwise bias and the inference-time BN scale and offset.
fn pack(
    tensors: &HashMap<&str, &TensorProto<'_>>,
    data: &[u8],
    prefix: &str,
    layer: usize,
    width: usize,
) -> Result<Vec<f32>, ChildError> {
    let field = |suffix: String| {
        let key = format!("{prefix}{suffix}");
        tensors
            .get(key.as_str())
            .and_then(|t| floats(t, data))
            .ok_or_else(|| error(format!("Invalid ReDimNet tensor {key}")))
    };
    let mut row = field(format!("conv{layer}.weight"))?;
    row.extend(field(format!("conv{layer}pw.weight"))?);
    row.extend(field(format!("conv{layer}pw.bias"))?);
    let scale = field(format!("bn{layer}.weight"))?;
    let bias = field(format!("bn{layer}.bias"))?;
    let mu = field(format!("bn{layer}.running_mean"))?;
    let var = field(format!("bn{layer}.running_var"))?;
    let scale: Vec<_> = scale
        .iter()
        .zip(var)
        .map(|(s, v)| s / (v + 1e-5).sqrt())
        .collect();
    row.extend(&scale);
    row.extend(bias.iter().zip(mu).zip(scale).map(|((b, m), s)| b - m * s));
    if row.len() != width * (12 + width) {
        return Err(error("Incompatible ReDimNet convolution dimensions"));
    }
    Ok(row)
}

fn floats(t: &TensorProto<'_>, data: &[u8]) -> Option<Vec<f32>> {
    let bytes = if t.external_data().is_empty() {
        t.as_raw()?
    } else {
        let field = |s| {
            t.external_data()
                .iter()
                .find(|v| v.key == s)?
                .value
                .parse::<usize>()
                .ok()
        };
        let start = field("offset")?;
        data.get(start..start.checked_add(field("length")?)?)?
    };
    let (values, tail) = bytes.as_chunks::<2>();
    tail.is_empty().then(|| {
        values
            .iter()
            .map(|&v| half::f16::from_le_bytes(v).to_f32())
            .collect()
    })
}

#[derive(Clone)]
struct Voice {
    gpu: Arc<Gpu>,
    name: &'static str,
    width: usize,
    weights: Vec<Buffer>,
    depth: Buffer,
    spatial: wgpu::ComputePipeline,
    point: wgpu::ComputePipeline,
}
impl Operator for Voice {
    type Kernel<'a> = BoxedKernel<'a>;
    fn name(&self) -> &str {
        self.name
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [OperatorInput::required(TensorElementType::Float32)]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    fn create_kernel<'a>(&self, _: &KernelContext<'a>) -> ort::Result<Self::Kernel<'a>> {
        let v = self.clone();
        Ok(Box::new(move |ctx: &ComputeContext| {
            let x = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("missing data"))?;
            let (shape, input) = x.try_extract_tensor::<f32>()?;
            let mut output = ctx
                .output(0, shape.to_vec())?
                .ok_or_else(|| ort::Error::new("no output"))?;
            let (_, out) = output.try_extract_tensor_mut::<f32>()?;
            v.run(shape, input, out)
        }))
    }
}
impl Voice {
    fn run(&self, shape: &[i64], input: &[f32], out: &mut [f32]) -> ort::Result<()> {
        let g = &self.gpu;
        g.check()?;
        let bytes = std::mem::size_of_val(input) as u64;
        if bytes > g.input.size()
            || shape.len() != 4
            || shape[0] != 1
            || shape[1] != self.width as i64
            || shape[2] <= 0
            || shape[3] <= 0
            || input.len() != out.len()
        {
            return Err(ort::Error::new(format!("invalid shape {shape:?}")));
        }
        let c = self.width as u32;
        let (h, w) = (shape[2] as u32, shape[3] as u32);
        g.queue
            .write_buffer(&g.input, 0, bytemuck::cast_slice(input));
        let mut encoder = g.device.create_command_encoder(&Default::default());
        // Two dispatches per half of a residual block. Spatial writes the
        // 3x3 result to depth, point reads it and writes either the temporary
        // activation (even) or the updated residual in g.input (odd).
        for (i, bank) in self.weights.iter().enumerate() {
            let arg = g
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    usage: Usage::UNIFORM,
                    contents: bytemuck::cast_slice(&[c, h, w, (i % 2) as u32]),
                });
            for (pipe, x, y) in [
                (&self.spatial, (h * w).div_ceil(256), c),
                (&self.point, (h * w).div_ceil(64), c / 32),
            ] {
                let buffers = [&g.input, &g.output, &self.depth, bank, &arg];
                let entries: Vec<_> = buffers
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: v.as_entire_binding(),
                    })
                    .collect();
                let bind = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &entries,
                });
                g.check()?;
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&g.input, 0, &g.readback, 0, bytes);
        g.queue.submit([encoder.finish()]);
        g.read(bytes, bytemuck::cast_slice_mut(out))
    }
}
