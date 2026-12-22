"""Independent CPU reference for one RGB fixture and its gateway BF16 file.
Pass the pinned original shard, exact post-resize RGB bytes, width, height, and BF16 result.
"""
import json, math, struct, sys
import torch
from torch.nn import functional as F

source, rgb, width, height, result = sys.argv[1:]
width, height = int(width), int(height)
with open(source, 'rb') as f:
    index=json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
    base=f.tell()
    f.seek(0,2)
    data=torch.from_file(source, size=f.tell()//2, dtype=torch.bfloat16)

def weight(name):
    spec=index[name+'.weight']
    a,b=spec['data_offsets']
    return data[(a+base)//2:(b+base)//2].view(*spec['shape'])

def norm(x,name):
    return F.rms_norm(x.float(),(2048,),weight(name).float(),eps=1e-5).bfloat16()

def linear(x,name):
    return F.linear(x,weight(name))

def rot(z):
    z=torch.view_as_complex(z.float().reshape(-1,16,64,2))
    return torch.view_as_real(z*phase[:,None,:]).flatten(-2).bfloat16()

w,h=width//14,height//14
pixels=torch.frombuffer(bytearray(open(rgb,'rb').read()),dtype=torch.uint8).view(height,width,3)
mean=torch.tensor([.48145466,.4578275,.40821073])
std=torch.tensor([.26862954,.26130258,.27577711])
pixels=((pixels.float()/255-mean)/std).permute(2,0,1)[None].bfloat16()
x=F.conv2d(pixels,weight('vision_encoder.patch_conv'),stride=14).flatten(2).transpose(1,2)[0].contiguous()
x=norm(x,'vision_encoder.ln_pre')
freq=10000**(-torch.arange(64).float()/64)
ypos,xpos=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
angles=torch.cat([torch.outer(ypos.flatten(),freq[::2]),torch.outer(xpos.flatten(),freq[1::2])],dim=-1)
phase=torch.polar(torch.ones_like(angles),angles)
for layer in range(30):
    prefix=f'vision_encoder.transformer.layers.{layer}.'
    n=norm(x,prefix+'attention_norm')
    q,k,v=[linear(n,prefix+'attention.w'+p).view(-1,16,128) for p in 'qkv']
    a=F.scaled_dot_product_attention(rot(q).transpose(0,1),rot(k).transpose(0,1),v.transpose(0,1))
    x=x+linear(a.transpose(0,1).reshape(-1,2048),prefix+'attention.wo')
    n=norm(x,prefix+'ffn_norm')
    ff=prefix+'feed_forward.w'
    x=x+linear(F.silu(linear(n,ff+'1'))*linear(n,ff+'3'),ff+'2')
x=norm(x,'pre_mm_projector_norm').T.reshape(1,2048,h,w)
x=F.unfold(x.float(),kernel_size=2,stride=2)[0].T.bfloat16()
x=linear(x,'patch_merger.merging_layer')
x=linear(F.gelu(linear(x,'vision_language_adapter.w_in'),approximate='tanh'),'vision_language_adapter.w_out')
a=x.float()
b=torch.frombuffer(bytearray(open(result,'rb').read()),dtype=torch.bfloat16).float().view_as(a)
cos=F.cosine_similarity(a,b,dim=1)
print(json.dumps(dict(rows=len(x),mean_cosine=cos.mean().item(),min_cosine=cos.min().item(),
    global_cosine=F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item(),rmse=(a-b).square().mean().sqrt().item())))
assert torch.isfinite(b).all() and cos.mean()>.98
