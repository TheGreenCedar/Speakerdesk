// MossFormer2 shared FLASH and gated FSMN blocks. X, Y and Z are
// time-major. Matrix dimensions below count groups of four channels.
struct Dispatch {
    frames:u32, width:u32, inner:u32, mode:u32,
    weight:u32, bias:u32, activation:u32, extra:u32,
}
@group(0) @binding(0) var<storage,read> x:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> y:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> z:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> w:array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p:Dispatch;

fn sigmoid(a:vec4<f32>)->vec4<f32>{return 1./(1.+exp(-a));}
fn prelu(a:vec4<f32>,ratio:vec4<f32>)->vec4<f32>{
    return max(a,vec4<f32>(0.))+min(a,vec4<f32>(0.))*ratio;
}

// Variant 0 is a dense layer. 1..4 implement grouped QK, full K'V,
// full Q(K'V) and grouped attention respectively. Padding contributes zero
// and never enters the length divisor.
fn a_value(row:u32, k:u32)->vec4<f32>{
    if p.mode==2u {
        var v=vec4<f32>(0.);
        for(var j=0u;j<4u;j++){
            let r=k*4u+j;
            if r<p.frames {v[j]=x[(3u*p.frames+r)*32u+row/4u][row%4u];}
        }
        return v;
    }
    if row>=p.frames {return vec4<f32>(0.);}
    let offset=select(0u,p.frames,p.mode==3u);
    return x[(offset+row)*p.inner+k];
}
fn b_value(row:u32,k:u32,c:u32)->vec4<f32>{
    if p.mode==0u {return w[p.weight+k*p.width+c];}
    let start=row/256u*256u;
    if p.mode==1u {
        var v=vec4<f32>(0.);
        for(var j=0u;j<4u;j++){
            let t=start+c*4u+j;
            if t<p.frames {v[j]=y[(2u*p.frames+t)*32u+k/4u][k%4u];}
        }
        return v;
    }
    let t=select(k,k+start,p.mode==4u);
    if p.mode!=3u && t>=p.frames {return vec4<f32>(0.);}
    return y[t*p.width+c];
}
fn write_value(row:u32,c:u32,v:vec4<f32>){
    if p.mode!=2u && row>=p.frames {return;}
    let i=row*p.width+c;
    var val=v;
    if p.mode==1u {
        let q=max(v/256.,vec4<f32>(0.)); val=q*q;
    } else if p.mode==2u { val/=f32(p.frames); }
    else if p.mode==0u && p.activation!=0u {
        val+=w[p.bias+c];
        if p.activation==2u {val*=sigmoid(val);}
        if p.activation==3u {val=max(val,vec4<f32>(0.));}
        if p.activation==4u {val=prelu(val,w[p.extra]);}
    }
    if p.mode==4u || p.activation==5u { val+=z[i]; }
    z[i]=val;
}

// One tile of 64 rows by 64 channels, as in the Nemotron encoder.
var<workgroup> a:array<vec4<f32>,256>;
var<workgroup> b:array<vec4<f32>,256>;
@compute @workgroup_size(256)
fn product(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) t:u32){
    let row=g.y*64u;
    let col=g.x*16u;
    let r=t/16u;
    let c=t%16u;
    var a0=vec4<f32>(0.); var a1=a0; var a2=a0; var a3=a0;
    for(var start=0u;start<p.inner;start+=4u){
        a[t]=a_value(row+t/4u,start+t%4u);
        b[t]=b_value(row,4u*start+r,col+c);
        workgroupBarrier();
        for(var i=0u;i<4u;i++){
            let s0=a[r*4u+i];let s1=a[r*4u+i+64u];
            let s2=a[r*4u+i+128u];let s3=a[r*4u+i+192u];
            for(var j=0u;j<4u;j++){
                let v=b[i*64u+j*16u+c];
                a0=fma(v,vec4<f32>(s0[j]),a0);
                a1=fma(v,vec4<f32>(s1[j]),a1);
                a2=fma(v,vec4<f32>(s2[j]),a2);
                a3=fma(v,vec4<f32>(s3[j]),a3);
            }
        }
        workgroupBarrier();
    }
    write_value(row+r,col+c,a0);write_value(row+r+16u,col+c,a1);
    write_value(row+r+32u,col+c,a2);write_value(row+r+48u,col+c,a3);
}

var<workgroup> sums:array<vec4<f32>,256>;
fn sum(t:u32,v:vec4<f32>)->vec4<f32>{
    sums[t]=v;
    workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u) {
        if t<stride { sums[t]+=sums[t+stride]; }
        workgroupBarrier();
    }
    let s=sums[0];
    workgroupBarrier();
    return s;
}
fn total(v:vec4<f32>)->f32{return dot(v,vec4<f32>(1.));}
// 0: LayerNorm. 1: shifted RMSNorm. 2: RMSNorm. 3: residual LayerNorm.
@compute @workgroup_size(256)
fn norm(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) t:u32){
    let idx=g.x*p.width+t;
    var v=vec4<f32>(0.);
    if t<p.width{
        v=x[idx];
        if p.mode==1u && t<64u {
            v=vec4<f32>(0.);
            if g.x!=0u {v=x[idx-p.width];}
        }
        if p.mode==3u { v+=y[idx]; }
    }
    let count=f32(p.width*4u);
    if p.mode==0u || p.mode==3u {
        let mu=total(sum(t,v))/count;
        if t<p.width {v-=vec4<f32>(mu);}
    }
    let var0=total(sum(t,v*v))/count;
    if t<p.width{
        if p.mode==0u || p.mode==3u {
            z[idx]=v*inverseSqrt(var0+1e-5)*w[p.weight+t]+w[p.bias+t];
        }else{
            z[idx]=v*inverseSqrt(max(var0,1e-10))*w[p.weight];
        }
    }
}
@compute @workgroup_size(128)
fn heads(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) t:u32){
    let lane=t%32u;
    let i=g.x*32u+lane;
    var value=x[i]*w[p.weight+t]+w[p.bias+t];
    if lane<8u{
        let angle=f32(g.x)*w[p.extra+lane/2u];
        let v=select(angle.xxyy,angle.zzww,lane%2u==1u);
        value=value*cos(v)+value.yxwz*vec4<f32>(-1.,1.,-1.,1.)*sin(v);
    }
    z[(t/32u*p.frames+g.x)*32u+lane]=value;
}
// Tap-major kernels with zero extension. In the second dilated layer,
// consecutive pairs of channels in the concatenated input form one group.
@compute @workgroup_size(256)
fn conv(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x+gid.y*p.width; if gid.x>=p.width{return;}
    if i>=p.frames*p.width{return;}
    let row=i/p.width;
    let c=i%p.width;
    var v=vec4<f32>(0.);
    let dilation=select(1u,2u,p.mode==2u);
    for(var k=0u;k<p.inner;k++){
        let pos=row+(k-p.inner/2u)*dilation;
        if pos>=p.frames{continue;}
        let j=pos*p.width+c;
        let h=p.weight+k*p.width+c;
        if p.mode==2u{
            let j0=pos*64u+(2u*c)%64u;
            let l=select(x[j0],y[j0],c>=32u);
            let r=select(x[j0+1u],y[j0+1u],c>=32u);
            v+=vec4<f32>(l.xz,r.xz)*w[h]+vec4<f32>(l.yw,r.yw)*w[h+39u*64u];
        }else{v+=x[j]*w[h];}
    }
    if p.inner==17u {v+=x[i];}
    if p.mode==3u {v+=z[i];}
    z[i]=v;
}
@compute @workgroup_size(256)
fn gate(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x+gid.y*p.width; if gid.x>=p.width{return;}
    if i>=p.frames*p.width{return;}
    if p.mode==0u{
        let offset=i/256u*512u+i%256u;
        z[i]=x[offset+256u]*y[offset]*sigmoid(x[offset]*y[offset+256u]);
    }else{z[i]=(z[i]+x[i])*y[i];}
}
// Instance normalization over time, followed by channel-wise PReLU.
@compute @workgroup_size(256)
fn instance_norm(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) t:u32){
    var v=vec4<f32>(0.);
    for(var i=t;i<p.frames;i+=256u){v+=x[i*64u+g.x];}
    let mu=sum(t,v)/f32(p.frames);
    v=vec4<f32>(0.);
    for(var i=t;i<p.frames;i+=256u){
        let d=x[i*64u+g.x]-mu;
        v+=d*d;
    }
    let mult=inverseSqrt(sum(t,v)/f32(p.frames)+1e-5)*w[p.weight+g.x];
    for(var i=t;i<p.frames;i+=256u){
        let j=i*64u+g.x;
        z[j]=prelu((x[j]-mu)*mult+w[p.bias+g.x],w[p.extra+g.x]);
    }
}
