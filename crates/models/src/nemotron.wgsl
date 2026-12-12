// Nemotron encoder for the pinned model. Each bank holds a single layer's
// float32 weights in vec4 units. QKV, attention output, expansion and
// contraction start at 0, 196608, 262144, 524288 respectively. Two pairs
// of norm parameters and the three biases follow at 786432.
// sizes.x is total frames including lookahead. sizes.y masks padded keys.
@group(0) @binding(0) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> hidden: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> scratch: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> cosine: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> sine: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> sizes: vec4<u32>;

var<workgroup> sums: array<vec2<f32>, 128>;
fn norm(group: u32, lane: u32, base: u32) {
    let ix = group*128u+lane;
    let x = state[ix];
    sums[lane] = vec2<f32>(dot(x, vec4<f32>(1.0)), dot(x, x));
    workgroupBarrier();
    for (var stride = 64u; stride>0u; stride /= 2u) {
        if (lane<stride) { sums[lane] += sums[lane+stride]; }
        workgroupBarrier();
    }
    let s = sums[0]/512.0;
    let z = (x-vec4<f32>(s.x))*inverseSqrt(max(0.0, s.y-s.x*s.x)+1e-5);
    hidden[ix] = z*w[base+lane]+w[base+128u+lane];
}
@compute @workgroup_size(128)
fn norm1(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) { norm(group.x, lane, 786432u); }
@compute @workgroup_size(128)
fn norm2(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) { norm(group.x, lane, 786688u); }

// GELU with a single-precision erf approximation.
fn gelu(x: vec4<f32>)->vec4<f32> {
    let v = abs(x)/sqrt(2.0);
    let t = 1.0/(1.0+0.3275911*v);
    let p = (((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t);
    return (x+abs(x)*(1.0-p*exp(-v*v)))*0.5;
}

var<workgroup> a: array<vec4<f32>, 256>;
var<workgroup> b: array<vec4<f32>, 256>;

fn write_out(phase: u32, ix: u32, col: u32, v: vec4<f32>) {
    if (phase == 0u) { scratch[ix] = v; }
    else if (phase == 1u) { state[ix] += v+w[786944u+col]; }
    else if (phase == 2u) { scratch[ix] = gelu(v+w[787072u+col]); }
    else { state[ix] += v+w[787584u+col]; }
}

// Each workgroup covers 64 rows x 64 channels, sweeping 16 input channels
// per step. Each lane maintains four rows of four output channels.
fn product(phase: u32, base: u32, k: u32, n: u32, g: vec3<u32>, t: u32) {
    let row = g.y*64u;
    let col = g.x*16u;
    let r = t/16u;
    let c = t%16u;
    var r0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0);
    var r3 = vec4<f32>(0.0);
    for (var start = 0u; start<k; start += 4u) {
        let ix = min(row+t/4u, sizes.x-1u)*k+start+t%4u;
        if (phase == 3u) { a[t] = scratch[ix]; }else{ a[t] = hidden[ix]; }
        b[t] = w[base+(start*4u+r)*n+col+c];
        workgroupBarrier();
        for (var i = 0u; i<4u; i++) {
            let s0 = a[r*4u+i];
            let s1 = a[r*4u+i+64u];
            let s2 = a[r*4u+i+128u];
            let s3 = a[r*4u+i+192u];
            for (var j = 0u; j<4u; j++) {
                let v = b[i*64u+j*16u+c];
                r0 = fma(v, vec4<f32>(s0[j]), r0);
                r1 = fma(v, vec4<f32>(s1[j]), r1);
                r2 = fma(v, vec4<f32>(s2[j]), r2);
                r3 = fma(v, vec4<f32>(s3[j]), r3);
            }
        }
        workgroupBarrier();
    }
    let ix = (row+r)*n+col+c;
    if (row+r<sizes.x) { write_out(phase, ix, col+c, r0); }
    if (row+r+16u<sizes.x) { write_out(phase, ix+16u*n, col+c, r1); }
    if (row+r+32u<sizes.x) { write_out(phase, ix+32u*n, col+c, r2); }
    if (row+r+48u<sizes.x) { write_out(phase, ix+48u*n, col+c, r3); }
}
@compute @workgroup_size(256)
fn qkv(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) { product(0u, 0u, 128u, 384u, g, t); }
@compute @workgroup_size(256)
fn project(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) { product(1u, 196608u, 128u, 128u, g, t); }
@compute @workgroup_size(256)
fn expand(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) { product(2u, 262144u, 128u, 512u, g, t); }
@compute @workgroup_size(256)
fn contract(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) { product(3u, 524288u, 512u, 128u, g, t); }
@compute @workgroup_size(128)
fn rotate(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = group.x*384u+t/8u*16u+t%8u;
    let ix = group.x*8u+t%8u;
    let u = scratch[i];
    let v = scratch[i+8u];
    scratch[i] = u*cosine[ix]-v*sine[ix];
    scratch[i+8u] = u*sine[ix]+v*cosine[ix];
}
// One workgroup per query and head. The frame bound includes both the
// low-latency history and the longest offline chunk (checked by the host).
var<workgroup> scores: array<f32, 768>;
var<workgroup> tmp: array<f32, 128>;
@compute @workgroup_size(128)
fn attend(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let row = g.x;
    let head = g.y*16u;
    var max_score = -1e30;
    for (var pos = t; pos<sizes.y; pos += 128u) {
        var score = 0.0;
        for (var j = 0u; j<16u; j++) {
            score += dot(scratch[row*384u+head+j], scratch[pos*384u+128u+head+j]);
        }
        scores[pos] = score*0.125;
        max_score = max(max_score, score*0.125);
    }
    tmp[t] = max_score;
    workgroupBarrier();
    for (var stride = 64u; stride>0u; stride /= 2u) {
        if (t<stride) { tmp[t] = max(tmp[t], tmp[t+stride]); }
        workgroupBarrier();
    }
    max_score = tmp[0];
    var total = 0.0;
    for (var pos = t; pos<sizes.y; pos += 128u) {
        let e = exp(scores[pos]-max_score);
        total += e;
        scores[pos] = e;
    }
    workgroupBarrier();
    tmp[t] = total;
    workgroupBarrier();
    for (var stride = 64u; stride>0u; stride /= 2u) {
        if (t<stride) { tmp[t] += tmp[t+stride]; }
        workgroupBarrier();
    }
    let d = t%16u;
    var v = vec4<f32>(0.0);
    for (var pos = t/16u; pos<sizes.y; pos += 8u) {
        v += scores[pos]*scratch[pos*384u+256u+head+d];
    }
    a[t] = v;
    workgroupBarrier();
    if (t<16u) {
        var y = vec4<f32>(0.0);
        for (var i = 0u; i<8u; i++) { y += a[t+i*16u]; }
        hidden[row*128u+head+t] = y/tmp[0];
    }
}
