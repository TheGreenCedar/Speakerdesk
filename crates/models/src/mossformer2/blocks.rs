//! Shared Vulkan backend for the 48 FLASH/FSMN blocks. Each step consumes a
//! complete CPU activation and returns a new one, preserving the cancellation
//! boundary and allowing a retry against the original CPU graph.
use super::weights_gpu::{self, Packed, Tensors};
use candle_core::Tensor;
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

const MAX_FRAMES: u32 = 49_000;
const BLOCKS: usize = 48;
// Shader activation values in blocks.wgsl::write_value.
const LINEAR: u32 = 0;
const SILU: u32 = 2;
const RELU: u32 = 3;
const PRELU: u32 = 4;
const RESIDUAL: u32 = 5;

struct Bank {
    buffer: Buffer,
    offsets: HashMap<String, u32>,
}
struct Workspace {
    state: Buffer,
    temp: [Buffer; 6],
    output: Buffer,
    capacity: u32,
}
pub(super) struct Blocks {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    kernels: HashMap<&'static str, wgpu::ComputePipeline>,
    banks: Vec<Bank>,
    workspace: Option<Workspace>,
    failed: Arc<AtomicBool>,
}
#[cfg(target_os = "linux")]
fn cpu_requested() -> bool {
    std::env::var("SPEAKERDESK_LINUX_CPU").as_deref() == Ok("1")
}
impl Blocks {
    pub fn three(tensors: &HashMap<String, Tensor>) -> Option<Self> {
        #[cfg(target_os = "linux")]
        if cpu_requested() {
            return None;
        }
        Self::load("three-voice", |i| weights_gpu::three(tensors, i))
    }
    #[cfg(target_os = "linux")]
    pub fn pair(directory: &std::path::Path) -> Option<Self> {
        if cpu_requested() {
            return None;
        }
        let bytes = std::fs::read(directory.join("mossformer.weights")).ok()?;
        Self::load("two-voice", |i| weights_gpu::pair(directory, i, &bytes))
    }
    fn load(name: &str, get: impl Fn(usize) -> Option<Tensors>) -> Option<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let mut adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        adapters.sort_by_key(|a| a.get_info().device_type != wgpu::DeviceType::DiscreteGpu);
        for adapter in adapters {
            let info = adapter.get_info();
            if !matches!(
                info.device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            ) {
                continue;
            }
            if let Some(mut gpu) = Self::new(&adapter, &get)
                && gpu.verify(name)
            {
                eprintln!("Using Vulkan {name} separation blocks on {}", info.name);
                return Some(gpu);
            }
            eprintln!("Vulkan {name} separation check failed on {}", info.name);
        }
        None
    }
    fn new(adapter: &wgpu::Adapter, get: &impl Fn(usize) -> Option<Tensors>) -> Option<Self> {
        let limit = adapter
            .limits()
            .max_storage_buffer_binding_size
            .min(MAX_FRAMES * 2048 * 4);
        let limits = wgpu::Limits {
            max_buffer_size: u64::from(limit),
            max_storage_buffer_binding_size: limit,
            ..wgpu::Limits::downlevel_defaults()
        };
        if !limits.check_limits(&adapter.limits()) {
            return None;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .ok()?;
        let failed = Arc::new(AtomicBool::new(false));
        let lost = failed.clone();
        device.set_device_lost_callback(move |_, _| lost.store(true, Ordering::Release));
        let error = failed.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            if !error.swap(true, Ordering::AcqRel) {
                eprintln!("MossFormer Vulkan error: {e}");
            }
        }));
        let shader = device.create_shader_module(wgpu::include_wgsl!("blocks.wgsl"));
        if failed.load(Ordering::Acquire) {
            return None;
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &std::array::from_fn::<_, 5, _>(|i| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 4 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: i != 2 }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let kernels = ["norm", "product", "conv", "heads", "gate", "instance_norm"]
            .into_iter()
            .map(|name| {
                let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline),
                    module: &shader,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (name, p)
            })
            .collect();
        let mut banks = Vec::new();
        for i in 0..BLOCKS {
            if failed.load(Ordering::Acquire) {
                return None;
            }
            let p = Packed::new(get(i)?)?;
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&p.data),
                usage: Usage::STORAGE,
            });
            banks.push(Bank {
                buffer,
                offsets: p.offsets,
            });
        }
        Some(Self {
            device,
            queue,
            layout,
            kernels,
            banks,
            workspace: None,
            failed,
        })
    }
    fn verify(&mut self, name: &str) -> bool {
        let mut row = (0..263 * 512)
            .map(|i| ((i * 71) % 127) as f32 / 64. - 1.)
            .collect::<Vec<_>>();
        for i in 0..BLOCKS {
            let Some(result) = self.run(i, &row) else {
                return false;
            };
            row = result;
        }
        // Independent CPU outputs of the 48 original stages, with an odd
        // number of frames to exercise both full and padded attention groups.
        let expected = match name {
            "two-voice" => [
                5.558655, 47.85596, 17.15848, -11.716791, 30.77272, 66.855385, 34.97159, -1.6882553,
            ],
            "three-voice" => [
                -11.776561, 12.036388, -6.4218197, -3.5824022, 1.3894026, 6.1568108, 3.1511364,
                -25.814445,
            ],
            _ => return false,
        };
        [7, 811, 1024, 9903, 45302, 72222, 129844, 134331]
            .into_iter()
            .zip(expected)
            .all(|(i, v)| (row[i] - v).abs() < 0.002)
    }
    fn allocate(&mut self, n: u32) {
        // A full 24.5 second passage can need >1 GiB. Drop any previous
        // workspace before reserving a larger one on the same adapter.
        self.workspace = None;
        let buffer = |size, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let words = u64::from(n) * 4;
        let state = buffer(
            words * 512,
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let output = buffer(words * 512, Usage::MAP_READ | Usage::COPY_DST);
        let temp = [2048, 2048, 1024, 1024, 256, 256]
            .map(|channels| buffer((words * channels).max(128 * 2048 * 4), Usage::STORAGE));
        self.workspace = Some(Workspace {
            state,
            temp,
            output,
            capacity: n,
        });
    }
    fn valid(&self) -> bool {
        !self.failed.load(Ordering::Acquire)
    }
    pub fn run(&mut self, stage: usize, input: &[f32]) -> Option<Vec<f32>> {
        let n = u32::try_from(input.len() / 512).ok()?;
        if !self.valid()
            || n == 0
            || n > self.device.limits().max_storage_buffer_binding_size / 8192
            || !input.len().is_multiple_of(512)
        {
            return None;
        }
        if self.workspace.as_ref().is_none_or(|ws| ws.capacity < n) {
            self.allocate(n);
        }
        let ws = self.workspace.as_ref()?;
        if !self.valid() {
            return None;
        }
        self.queue
            .write_buffer(&ws.state, 0, bytemuck::cast_slice(input));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut layer = Layer {
            gpu: self,
            bank: self.banks.get(stage)?,
            encoder: &mut encoder,
            n,
        };
        if stage.is_multiple_of(2) {
            layer.flash(ws)?;
        } else {
            layer.fsmn(ws)?;
        }
        let size = std::mem::size_of_val(input) as u64;
        encoder.copy_buffer_to_buffer(&ws.state, 0, &ws.output, 0, size);
        self.queue.submit([encoder.finish()]);
        let read = ws.output.slice(..size);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        read.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(30)),
            })
            .ok()?;
        receiver.try_recv().ok()?.ok()?;
        let output = bytemuck::cast_slice::<_, f32>(&read.get_mapped_range()).to_vec();
        ws.output.unmap();
        // Keep scratch across blocks, not between independent passages.
        // All resumable session state has already returned to the CPU.
        if stage + 1 == BLOCKS {
            self.workspace = None;
        }
        (self.valid() && output.iter().all(|x| x.is_finite())).then_some(output)
    }
}

struct Layer<'a> {
    gpu: &'a Blocks,
    bank: &'a Bank,
    encoder: &'a mut wgpu::CommandEncoder,
    n: u32,
}
impl Layer<'_> {
    fn dispatch(&mut self, op: &str, src: [&Buffer; 2], dst: &Buffer, params: [u32; 7]) {
        let [width, inner, mode, weight, bias, activation, extra] = params;
        let data = [self.n, width, inner, mode, weight, bias, activation, extra];
        let device = &self.gpu.device;
        let args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&data),
            usage: Usage::UNIFORM,
        });
        let buffers = [src[0], src[1], dst, &self.bank.buffer, &args];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.gpu.layout,
            entries: &std::array::from_fn::<_, 5, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            }),
        });
        let (x, y) = match op {
            "product" => (width / 16, if mode == 2 { 2 } else { self.n.div_ceil(64) }),
            "norm" | "heads" => (self.n, 1),
            "instance_norm" => (64, 1),
            _ => (width.div_ceil(256), self.n),
        };
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.gpu.kernels[op]);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    fn param(&self, key: &str) -> Option<u32> {
        self.bank.offsets.get(key).copied()
    }
    fn norm(&mut self, key: &str, x: &Buffer, skip: &Buffer, dst: &Buffer) -> Option<()> {
        let mode = if std::ptr::eq(x, skip) { 0 } else { 3 };
        self.dispatch(
            "norm",
            [x, skip],
            dst,
            [
                64,
                0,
                mode,
                self.param(&format!("{key}.weight"))?,
                self.param(&format!("{key}.bias"))?,
                0,
                0,
            ],
        );
        Some(())
    }
    fn dense(
        &mut self,
        key: &str,
        x: &Buffer,
        dst: &Buffer,
        dim: [u32; 2],
        activation: u32,
    ) -> Option<()> {
        let weight = self.param(&format!("{key}.weight"))?;
        let bias = if activation == LINEAR {
            0
        } else {
            self.param(&format!("{key}.bias"))?
        };
        let extra = if activation == PRELU {
            self.param("conv1.1.weight")?
        } else {
            0
        };
        self.dispatch(
            "product",
            [x, x],
            dst,
            [dim[1] / 4, dim[0] / 4, 0, weight, bias, activation, extra],
        );
        Some(())
    }
    fn feed(
        &mut self,
        key: &str,
        x: &Buffer,
        temp: &Buffer,
        dst: &Buffer,
        dim: [u32; 2],
        residual: bool,
    ) -> Option<()> {
        self.dense(&format!("{key}.mdl.1"), x, temp, dim, SILU)?;
        let k = self.param(&format!("{key}.mdl.3.sequential.1.conv.weight"))?;
        self.dispatch(
            "conv",
            [temp, temp],
            dst,
            [dim[1] / 4, 17, if residual { 3 } else { 0 }, k, 0, 0, 0],
        );
        Some(())
    }
    fn flash(&mut self, ws: &Workspace) -> Option<()> {
        let [a, b, c, d, e, f] = &ws.temp;
        let x = &ws.state;
        let rms = self.param("to_hidden.mdl.0.g")?;
        self.dispatch("norm", [x, x], c, [128, 0, 1, rms, 0, 0, 0]);
        self.feed("to_hidden", c, b, a, [512, 2048], false)?;
        self.dispatch(
            "norm",
            [x, x],
            c,
            [128, 0, 1, self.param("to_qk.mdl.0.g")?, 0, 0, 0],
        );
        self.feed("to_qk", c, b, d, [512, 128], false)?;
        self.dispatch(
            "heads",
            [d, d],
            c,
            [
                0,
                0,
                0,
                self.param("qk_offset_scale.gamma")?,
                self.param("qk_offset_scale.beta")?,
                0,
                self.param("rotary_pos_emb.freqs")?,
            ],
        );
        // Modes 1–4 compute grouped QK, global KᵀV, then combine
        // Q(KᵀV) with the grouped attention. Widths count vec4 lanes.
        self.dispatch("product", [c, c], e, [64, 32, 1, 0, 0, 0, 0]);
        self.dispatch(
            "product",
            [c, a],
            f,
            [512, self.n.div_ceil(16) * 4, 2, 0, 0, 0, 0],
        );
        self.dispatch("product", [c, f], b, [512, 32, 3, 0, 0, 0, 0]);
        self.dispatch("product", [e, a], b, [512, 64, 4, 0, 0, 0, 0]);
        self.dispatch("gate", [b, a], d, [256, 0, 0, 0, 0, 0, 0]);
        self.dispatch(
            "norm",
            [d, d],
            c,
            [256, 0, 2, self.param("to_out.mdl.0.g")?, 0, 0, 0],
        );
        self.feed("to_out", c, b, x, [1024, 512], true)
    }
    fn fsmn(&mut self, ws: &Workspace) -> Option<()> {
        let [a, b, c, d, e, f] = &ws.temp;
        let x = &ws.state;
        self.dense("conv1.0", x, a, [512, 256], PRELU)?;
        self.norm("norm1", a, a, b)?;
        self.norm("gated_fsmn.to_u.mdl.0", b, b, c)?;
        self.feed("gated_fsmn.to_u", c, d, e, [256, 256], false)?;
        self.norm("gated_fsmn.to_v.mdl.0", b, b, c)?;
        self.feed("gated_fsmn.to_v", c, d, a, [256, 256], false)?;
        self.dense("gated_fsmn.fsmn.linear", e, c, [256, 256], RELU)?;
        self.dense("gated_fsmn.fsmn.project", c, d, [256, 256], LINEAR)?;
        for (i, left, out) in [(1, d, f), (2, f, d)] {
            let param = |name: &str| self.param(&format!("gated_fsmn.fsmn.conv.{name}{i}.weight"));
            let kernel = param("conv")?;
            let norm = param("norm")?;
            let prelu = param("prelu")?;
            let bias = self.param(&format!("gated_fsmn.fsmn.conv.norm{i}.bias"))?;
            self.dispatch("conv", [left, d], c, [64, 39, i, kernel, 0, 0, 0]);
            self.dispatch(
                "instance_norm",
                [c, c],
                out,
                [0, 0, 0, norm, bias, 0, prelu],
            );
        }
        self.dispatch("gate", [e, a], d, [64, 0, 1, 0, 0, 0, 0]);
        self.norm("norm2", d, b, c)?;
        self.dense("conv2", c, x, [256, 512], RESIDUAL)
    }
}
