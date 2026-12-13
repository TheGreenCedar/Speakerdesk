// Each 8 x 8 workgroup covers 32 frames and 32 output features.
// Packed nibbles are low-to-high. Symmetric scale per 32 input features.
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> packed: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> sizes: vec4<u32>;

var<workgroup> a: array<vec4<f32>,128>;
var<workgroup> b: array<vec4<f32>,128>;

fn dequantize(bits: u32, scale: f32, bias: f32) -> vec4<f32> {
    let values = (vec4<u32>(bits) >> vec4<u32>(0,4,8,12)) & vec4<u32>(15u);
    return vec4<f32>(values) * scale + vec4<f32>(bias);
}

// One decoded token has a single row. Parallelize that row across the
// input dimension instead of computing 32 identical copies of it.
fn decode_token(group: u32, tid: u32, k: u32) {
    var acc = vec4<f32>(0.);
    for (var col=tid*8u; col<k; col+=512u) {
        let x0 = x[col/4u];
        let x1 = x[col/4u+1u];
        for (var j=0u; j<4u; j++) {
            let bi = (4u*group+j)*k + col;
            let bits = packed[bi/8u];
            let s = scales[bi/32u];
            acc[j] += dot(x0, dequantize(bits,s,-8.0*s))
                    + dot(x1, dequantize(bits>>16u,s,-8.0*s));
        }
    }
    a[tid] = acc;
    for (var stride=32u; stride>0u; stride>>=1u) {
        workgroupBarrier();
        if (tid<stride) { a[tid] += a[tid+stride]; }
    }
    if (tid==0u) { out[group] = a[0]; }
}

@compute @workgroup_size(8,8)
fn project(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) work: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    let m = sizes.x;
    let n = sizes.y;
    let k = sizes.z;
    if (m == 1u) { decode_token(group.x, tid, k); return; }
    let frame = group.y*32u;
    let channel = group.x*32u;
    let f = frame + tid/2u;
    let c = channel + tid/2u;
    var acc: array<vec4<f32>,4>;
    for (var start=0u; start<k; start+=16u) {
        let col = start + (tid%2u)*8u;
        let ai = (min(f,m-1u)*k + col)/4u;
        a[tid*2u] = x[ai];
        a[tid*2u+1u] = x[ai+1u];
        let bi = c*k + col;
        let bits = packed[bi/8u];
        let scale = scales[bi/32u];
        let bias = -8.0*scale;
        b[tid*2u] = dequantize(bits,scale,bias);
        b[tid*2u+1u] = dequantize(bits>>16u,scale,bias);
        workgroupBarrier();
        for (var j=0u; j<4u; j++) {
            let w = work.x*16u + j;
            let w0=b[w];
            let w1=b[w+4u];
            let w2=b[w+8u];
            let w3=b[w+12u];
            for (var r=0u; r<4u; r++) {
                let v=a[work.y*16u+r*4u+j];
                acc[r] += vec4<f32>(dot(v,w0),dot(v,w1),dot(v,w2),dot(v,w3));
            }
        }
        workgroupBarrier();
    }
    for (var r=0u; r<4u; r++) {
        let row = frame+work.y*4u+r;
        if (row<m) { out[row*(n/4u)+channel/4u+work.x] = acc[r]; }
    }
}
