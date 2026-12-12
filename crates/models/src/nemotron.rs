//! Execute the 31 encoder blocks in a single Vulkan submission. The pinned
//! ONNX graph retains the feature projection, mask length, rotary coefficients,
//! final normalization and speaker heads. Cache updates remain with Session.
use super::*;
const LAYERS: usize = 31;
const FRAMES: u32 = 768;

pub(super) fn load(
    builder: ort::session::builder::SessionBuilder,
    bytes: &[u8],
    adapter: &wgpu::Adapter,
) -> Result<Session, ChildError> {
    if format!("{:x}", Sha256::digest(bytes))
        != "4da4e441ccd0d691caa5eab96207c814390de3e4f9f0d0b50657ef4be41c0115"
    {
        return Err(error("Unknown Nemotron graph"));
    }
    let mut model = onnx_rs::parse(bytes).map_err(error)?;
    let graph = model
        .graph
        .as_mut()
        .ok_or_else(|| error("Missing Nemotron graph"))?;
    let layers = Arc::new(Layers::new(&graph.initializer, adapter)?);
    // Each block in experiments/windows/nemotron/export.py starts at norm1
    // and ends with the feed-forward residual. The hash pins all node indices.
    let end = 23 + LAYERS * 49;
    let output = graph.node[end - 1].output.clone();
    graph.node.splice(
        23..end,
        [onnx_rs::ast::Node {
            op_type: OpType::Custom("NemotronEncoder"),
            domain: DOMAIN,
            input: vec!["LayerNormalization_34", "Cos_32", "Sin_33", "Add_20"],
            output,
            ..Default::default()
        }],
    );
    let used: std::collections::HashSet<_> = graph
        .node
        .iter()
        .flat_map(|n| n.input.iter().copied())
        .collect();
    graph.initializer.retain(|t| used.contains(t.name()));
    model.opset_import.push(OperatorSetId {
        domain: DOMAIN,
        version: 1,
    });
    let domain = OperatorDomain::new(DOMAIN)
        .map_err(error)?
        .add(Encoder(layers.clone()))
        .map_err(error)?;
    let session = builder
        .with_operators(domain)
        .map_err(error)?
        .commit_from_memory(&onnx_rs::encode(&model))
        .map_err(error)?;
    layers.gpu.check().map_err(error)?;
    Ok(session)
}

struct Layers {
    gpu: Gpu,
    cosine: Buffer,
    sine: Buffer,
    pipelines: Vec<wgpu::ComputePipeline>,
    layers: Vec<wgpu::BindGroup>,
}
impl Layers {
    fn new(tensors: &[TensorProto], adapter: &wgpu::Adapter) -> Result<Self, ChildError> {
        let gpu = Gpu::new(adapter, u64::from(FRAMES) * 2048 * 4, NEMOTRON_LIMITS)?;
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::include_wgsl!("nemotron.wgsl"));
        let entries: Vec<_> = (0..7)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 6 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding >= 3,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bindings],
            push_constant_ranges: &[],
        });
        let pipelines = [
            "norm1", "qkv", "rotate", "attend", "project", "norm2", "expand", "contract",
        ]
        .into_iter()
        .map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .collect();
        gpu.check().map_err(error)?;
        let buffer = |width| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(FRAMES) * width * 4,
                usage: Usage::STORAGE | Usage::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let hidden = buffer(512u64);
        let cosine = buffer(32u64);
        let sine = buffer(32u64);
        let mut layers = Vec::new();
        let tensors: HashMap<_, _> = tensors.iter().map(|t| (t.name(), t)).collect();
        // Concatenated in vec4 units as addressed by nemotron.wgsl. Each layer
        // shares its activations with the next one and owns one immutable matrix bank.
        for index in 0..LAYERS {
            let mut data = Vec::new();
            for suffix in [
                "attn.w_qkv.weight",
                "attn.out_proj.weight",
                "ffn.linear1.weight",
                "ffn.linear2.weight",
                "norm1.weight",
                "norm1.bias",
                "norm2.weight",
                "norm2.bias",
                "attn.out_proj.bias",
                "ffn.linear1.bias",
                "ffn.linear2.bias",
            ] {
                let name = format!("encoder.layers.{index}.{suffix}");
                let values = tensors
                    .get(name.as_str())
                    .and_then(|t| t.as_f32())
                    .ok_or_else(|| error("Missing Nemotron tensor"))?;
                data.extend_from_slice(&values);
            }
            if data.len() != 787712 * 4 {
                return Err(error(format!("Incorrect Nemotron weights: {}", data.len())));
            }
            let weights = gpu.upload(bytemuck::cast_slice(&data));
            let entries: Vec<_> = [
                &gpu.input,
                &hidden,
                &gpu.output,
                &weights,
                &cosine,
                &sine,
                &gpu.params,
            ]
            .into_iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
            layers.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bindings,
                entries: &entries,
            }));
            gpu.check().map_err(error)?;
        }
        Ok(Self {
            gpu,
            cosine,
            sine,
            pipelines,
            layers,
        })
    }
    fn run(&self, ctx: &ComputeContext) -> ort::Result<()> {
        let gpu = &self.gpu;
        gpu.check()?;
        let get = |i| {
            ctx.input(i)?
                .ok_or_else(|| ort::Error::new("Missing Nemotron input"))
        };
        let x = get(0)?;
        let (shape, values) = x.try_extract_tensor::<f32>()?;
        let m = (values.len() / 512) as u32;
        let valid = get(3)?.try_extract_tensor::<i64>()?.1[0] as u32;
        if m > FRAMES || valid > m || valid == 0 {
            return Err(ort::Error::new("Invalid Nemotron frame count"));
        }
        gpu.queue
            .write_buffer(&gpu.params, 0, bytemuck::cast_slice(&[m, valid, 0, 0]));
        let x = bytemuck::cast_slice(values);
        gpu.queue.write_buffer(&gpu.input, 0, x);
        for (i, buf) in [(1, &self.cosine), (2, &self.sine)] {
            gpu.queue.write_buffer(
                buf,
                0,
                bytemuck::cast_slice(get(i)?.try_extract_tensor::<f32>()?.1),
            );
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let rows = m.div_ceil(64);
            let grid = [
                (m, 1),
                (24, rows),
                (m, 1),
                (m, 8),
                (8, rows),
                (m, 1),
                (32, rows),
                (8, rows),
            ];
            for layer in &self.layers {
                pass.set_bind_group(0, layer, &[]);
                for (pipeline, (x, y)) in self.pipelines.iter().zip(grid) {
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(x, y, 1);
                }
            }
        }
        let bytes = x.len() as u64;
        encoder.copy_buffer_to_buffer(&gpu.input, 0, &gpu.readback, 0, bytes);
        gpu.queue.submit([encoder.finish()]);
        let mut output = ctx
            .output(0, shape.to_vec())?
            .ok_or_else(|| ort::Error::new("Missing Nemotron output"))?;
        let (_, out) = output.try_extract_tensor_mut::<f32>()?;
        gpu.read(bytes, bytemuck::cast_slice_mut(out))
    }
}

struct Encoder(Arc<Layers>);
impl Operator for Encoder {
    type Kernel<'a> = BoxedKernel<'a>;
    fn name(&self) -> &str {
        "NemotronEncoder"
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        use TensorElementType::*;
        [Float32, Float32, Float32, Int64].map(OperatorInput::required)
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    fn create_kernel<'a>(&self, _: &KernelContext<'a>) -> ort::Result<Self::Kernel<'a>> {
        let layers = self.0.clone();
        Ok(Box::new(move |ctx: &ComputeContext| layers.run(ctx)))
    }
}
