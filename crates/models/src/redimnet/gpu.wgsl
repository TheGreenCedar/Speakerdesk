// NCHW. Each group is a residual pair of depthwise 3x3 and pointwise 1x1
// convolutions. Keep the trained BN scale and bias at the original edges.
@group(0) @binding(0) var<storage,read_write> state:array<f32>;
@group(0) @binding(1) var<storage,read_write> tmp:array<f32>;
@group(0) @binding(2) var<storage,read_write> depth:array<f32>;
@group(0) @binding(3) var<storage,read> w:array<f32>;
@group(0) @binding(4) var<uniform> p:vec4<u32>;
fn depthwise(lane:u32,index:u32,second:bool)->f32{
    let height=p.y;let width=p.z;
    let n=height*width;
    let row=index/width;
    let col=index%width;
    let base=lane*n;
    var v=0.;
    for(var dy=0u;dy<3u;dy++){
        let y=row+dy-1u;
        if y>=height{continue;}
        for(var dx=0u;dx<3u;dx++){
            let x=col+dx-1u;
            if x>=width{continue;}
            let i=base+y*width+x;
            let k=lane*9u+dy*3u+dx;
            if second {v=fma(tmp[i],w[k],v);}else{v=fma(state[i],w[k],v);}
        }
    }
    return v;
}
@compute @workgroup_size(256)
fn spatial(@builtin(global_invocation_id) g:vec3<u32>){
    let n=p.y*p.z;
    if g.x<n{depth[g.y*n+g.x]=depthwise(g.y,g.x,p.w==1u);}
}

fn finish(index:u32,lane:u32,v:f32){
    let n=p.y*p.z;
    if index>=n{return;}
    let ix=lane*n+index;
    let b=p.x*(9u+p.x)+lane;
    let biased=v+w[b];
    let x=select(max(biased,0.),biased,p.w==1u);
    let y=fma(x,w[b+p.x],w[b+p.x*2u]);
    if p.w==1u{state[ix]=max(0.,state[ix]+y);}else{tmp[ix]=y;}
}

var<workgroup> a:array<f32,512>;
var<workgroup> b:array<f32,1024>;
@compute @workgroup_size(256)
fn point(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) t:u32){
    let n=p.y*p.z;
    let row=g.y*32u;
    let col=g.x*64u;
    let r=t/16u;
    let c=t%16u;
    var acc0=vec4<f32>(0.);
    var acc1=vec4<f32>(0.);
    for(var k=0u;k<p.x;k+=16u){
        a[t]=w[(row+r+9u)*p.x+k+c];
        a[t+256u]=w[(row+r+25u)*p.x+k+c];
        for(var j=0u;j<4u;j++){
            let q=t+256u*j;
            b[q]=depth[(k+q/64u)*n+min(n-1u,col+q%64u)];
        }
        workgroupBarrier();
        for(var j=0u;j<16u;j++){
            let u=j*64u+c;
            let features=vec4<f32>(b[u],b[u+16u],b[u+32u],b[u+48u]);
            acc0=fma(vec4<f32>(a[r*16u+j]),features,acc0);
            acc1=fma(vec4<f32>(a[r*16u+j+256u]),features,acc1);
        }
        workgroupBarrier();
    }
    for(var j=0u;j<4u;j++){
        finish(col+c+j*16u,row+r,acc0[j]);
        finish(col+c+j*16u,row+r+16u,acc1[j]);
    }
}
