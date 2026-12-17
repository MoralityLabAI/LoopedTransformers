"""LT-LOOPD-07: Aleph direct-A state-dict / fixed-visit torch reference port.
Source contract: DataGoblin c4be5d6, Agonist/cpu_runner/engine.py.
No downloads, no quantized packed-file support, no production fast path.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

SOURCE = 'c4be5d6bac554c771e9f9f7667efe981d97d7336'

@dataclass(frozen=True)
class Config:
    width: int = 2048
    vocab: int = 49152
    heads: int = 16
    kv: int = 4
    core_ff: int = 8960
    context: int = 2048
    blocks: int = 14
    core_start: int = 1
    core_end: int = 11
    shell_ff: int = 8192
    reasoning: int = 2
    answer: int = 1

    def __post_init__(self):
        if not (0 < self.width and 0 < self.vocab and 0 < self.kv <= self.heads and self.heads % self.kv == 0 and self.width % (2*self.heads) == 0 and 0 < self.context <= 4096 and 0 <= self.core_start < self.core_end <= self.blocks and self.reasoning >= 1 and self.answer >= 1 and min(self.core_ff,self.shell_ff)>0):
            raise ValueError('invalid geometry')

    @property
    def word(self):
        pre = tuple(range(self.core_start)); core = tuple(range(self.core_start,self.core_end))
        if (self.blocks,self.core_start,self.core_end)==(14,1,11):
            return pre + core*self.reasoning + (11,12)*self.answer + (13,)
        return pre + core*self.reasoning + tuple(range(self.core_end,self.blocks))*self.answer


def rms(x, layer):
    x = x.float()
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+torch.finfo(torch.float32).eps)*layer.weight.float()


def linear(x, layer):
    return F.linear(x.to(layer.weight.dtype),layer.weight)


def rope(x,start):
    d=x.size(-1); device=x.device
    freq=10000.0**(-torch.arange(0,d,2,device=device,dtype=torch.float32)/d)
    phase=torch.arange(start,start+x.size(-2),device=device,dtype=torch.float32)[:,None]*freq
    c,s=phase.cos().to(x.dtype),phase.sin().to(x.dtype); a,b=x[...,::2],x[...,1::2]
    return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2)


class Block(nn.Module):
    def __init__(self,cfg,ff,device):
        super().__init__(); d=cfg.width; self.h,self.kv,self.k=cfg.heads,cfg.kv,d//cfg.heads
        self.n1=nn.RMSNorm(d,device=device); self.n2=nn.RMSNorm(d,device=device)
        for name,inp,out in [('q',d,d),('kp',d,cfg.kv*self.k),('v',d,cfg.kv*self.k),('o',d,d),('up',d,ff),('gate',d,ff),('down',ff,d)]:
            setattr(self,name,nn.Linear(inp,out,bias=False,device=device))

    def forward(self,x,start,pair=None,*,write=True,causal=True,adapter=None):
        b,t,d=x.shape; z=rms(x,self.n1)
        q,k,v=linear(z,self.q),linear(z,self.kp),linear(z,self.v)
        if adapter is not None:
            dq,dk,dv=adapter(z).split((d,self.kv*self.k,self.kv*self.k),-1)
            q,k,v=q+dq.to(q.dtype),k+dk.to(k.dtype),v+dv.to(v.dtype)
        q=rope(q.view(b,t,self.h,self.k).transpose(1,2),start)
        k=rope(k.view(b,t,self.kv,self.k).transpose(1,2),start)
        v=v.view(b,t,self.kv,self.k).transpose(1,2)
        if pair is not None:
            ck,cv=pair; end=start+t
            if write:
                ck[:,:,start:end].copy_(k); cv[:,:,start:end].copy_(v)
                k,v=ck[:,:,:end],cv[:,:,:end]
            else:
                k,v=torch.cat((ck[:,:,:start],k),2),torch.cat((cv[:,:,:start],v),2)
        k,v=k.repeat_interleave(self.h//self.kv,dim=1),v.repeat_interleave(self.h//self.kv,dim=1)
        mask=None
        if causal and start:
            mask=torch.arange(start+t,device=x.device)[None,:] <= (start+torch.arange(t,device=x.device))[:,None]
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal and not start)
        x=x+linear(a.transpose(1,2).reshape(b,t,d),self.o).float(); z=rms(x,self.n2)
        return x+linear(F.silu(linear(z,self.gate))*linear(z,self.up),self.down).float()


@dataclass
class Cache:
    pairs: list
    tokens: list
    capacity: int


class Aleph(nn.Module):
    def __init__(self,cfg=Config(),device='cpu'):
        super().__init__(); self.cfg=cfg
        self.embed=nn.Embedding(cfg.vocab,cfg.width,device=device)
        self.blocks=nn.ModuleList(Block(cfg,cfg.core_ff if cfg.core_start<=i<cfg.core_end else cfg.shell_ff,device) for i in range(cfg.blocks))
        self.norm=nn.RMSNorm(cfg.width,device=device)

    def logits(self,x):
        return F.linear(rms(x,self.norm).to(self.embed.weight.dtype),self.embed.weight).float()

    def new_cache(self,cap):
        if not 0<cap<=self.cfg.context: raise ValueError('cache cap')
        w=self.embed.weight; shape=(1,self.cfg.kv,cap,self.cfg.width//self.cfg.heads)
        return Cache([(torch.empty(shape,device=w.device,dtype=w.dtype),torch.empty(shape,device=w.device,dtype=w.dtype)) for _ in self.cfg.word],[],cap)

    @torch.no_grad()
    def advance(self,cache,tokens):
        p=len(cache.tokens); tokens=list(tokens)
        if not tokens or p+len(tokens)>cache.capacity or any(type(t) is not int or not 0<=t<self.cfg.vocab for t in tokens): raise ValueError('token/context bound')
        x=self.embed(torch.tensor([tokens],device=self.embed.weight.device)).float()
        for j,i in enumerate(self.cfg.word): x=self.blocks[i](x,p,cache.pairs[j])
        cache.tokens.extend(tokens)
        return self.logits(x)[0]

    @torch.no_grad()
    def reference(self,tokens):
        x=self.embed(torch.tensor([tokens],device=self.embed.weight.device)).float()
        for i in self.cfg.word: x=self.blocks[i](x,0)
        return self.logits(x)[0]

    def shallow(self,cache,anchor,width,adapter):
        p=len(cache.tokens)
        if not 2<=width<=cache.capacity-p: raise ValueError('draft width')
        x=self.embed(torch.tensor([[anchor]],device=self.embed.weight.device)).float()
        x=torch.cat((x,adapter.mask.view(1,1,-1).expand(1,width-1,-1)),1)
        for j,i in enumerate(self.cfg.word[:adapter.visits]):
            x=self.blocks[i](x,p,cache.pairs[j],write=False,causal=False,adapter=adapter if j==0 else None)
        return self.logits(x)[0]


class Adapter(nn.Module):
    def __init__(self,cfg,rank=8,visits=1):
        super().__init__()
        if not 1<=visits<len(cfg.word) or rank<1: raise ValueError('draft depth/rank')
        self.visits=visits; self.mask=nn.Parameter(torch.zeros(cfg.width)); self.a=nn.Linear(cfg.width,rank,bias=False)
        self.b=nn.Linear(rank,cfg.width+2*cfg.kv*(cfg.width//cfg.heads),bias=False); nn.init.zeros_(self.b.weight)
    def forward(self,z): return self.b(self.a(z.float()))


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def load_checkpoint(path,expected,*,cfg=Config(),device='cuda',precision='bf16'):
    from safetensors.torch import load_file
    if precision not in ('fp32','bf16'): raise ValueError('precision must be fp32 or bf16')
    if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no fallback')
    if sha(path)!=expected.lower(): raise ValueError('checkpoint digest mismatch')
    state=load_file(str(path),device='cpu')
    if any(t.dtype!=torch.float32 for t in state.values()): raise ValueError('expected native FP32 export')
    m=Aleph(cfg,device='meta'); m.load_state_dict(state,strict=True,assign=True); del state
    m=m.to(device=device,dtype=torch.float32 if precision=='fp32' else torch.bfloat16).eval().requires_grad_(False)
    return m


def lookup(history,limit):
    for k in range(min(8,len(history)-1),1,-1):
        for i in range(len(history)-k-1,-1,-1):
            if history[i:i+k]==history[-k:]: return history[i+k:min(len(history),i+k+limit)]
    return []


def crop(cache,n):
    if not 0<=n<=len(cache.tokens): raise ValueError('rewind bound')
    del cache.tokens[n:]; return cache


def greedy_id(logits): return int(logits.argmax(-1).item())


def sync(model):
    if model.embed.weight.is_cuda: torch.cuda.synchronize(model.embed.weight.device)


@torch.no_grad()
def generate(model,prompt,n,width=1,mode='greedy',adapter=None,eos=None,cap=None,audit=False):
    import time
    cap=model.cfg.context if cap is None else cap
    if not prompt or n<0 or len(prompt)>cap or not 1<=width<=32 or mode not in ('greedy','lookup','adapter'): raise ValueError('invalid generation bounds')
    if mode=='adapter' and adapter is None: raise ValueError('adapter required')
    limit=min(n,cap-len(prompt)); sync(model); start=time.perf_counter(); cache=model.new_cache(cap); l=model.advance(cache,prompt)[-1]; sync(model); prefill=time.perf_counter()-start
    out=[]; counts=[0]*6; start=time.perf_counter()
    if mode=='greedy':
        for _ in range(limit):
            token=greedy_id(l); l=model.advance(cache,[token])[-1]; out.append(token)
            if token==eos: break
        sync(model); return dict(tokens=out,prefill_s=prefill,decode_s=time.perf_counter()-start,counts=[len(out),len(out),0,0,0,0])
    while len(out)<limit and (not out or out[-1]!=eos):
        anchor=greedy_id(l); k=min(width,limit-len(out)); cand=[anchor]
        if mode!='greedy' and k>1 and anchor!=eos:
            counts[2]+=1
            if mode=='lookup': cand+=lookup(cache.tokens+cand,k-1)
            else:
                q=model.shallow(cache,anchor,k,adapter); cand+=q[1:].argmax(-1).tolist(); counts[3]+=k
        p=len(cache.tokens); z=model.advance(cache,cand); a=1
        while a<len(cand) and cand[a]==greedy_id(z[a-1]): a+=1
        if eos in cand[:a]: a=cand[:a].index(eos)+1
        out.extend(cand[:a]); crop(cache,p+a); l=z[a-1]
        counts[0]+=1; counts[1]+=len(cand); counts[4]+=a-1; counts[5]+=len(cand)-1
        if audit:
            ref=model.new_cache(cap); q=model.advance(ref,prompt+out)[-1]
            assert greedy_id(q)==greedy_id(l)
            atol=5e-5 if l.dtype==torch.float32 and model.embed.weight.dtype==torch.float32 else .08
            torch.testing.assert_close(l,q,atol=atol,rtol=atol)
            for pair,other in zip(cache.pairs,ref.pairs):
                for a1,b1 in zip(pair,other): torch.testing.assert_close(a1[:,:,:len(cache.tokens)],b1[:,:,:len(cache.tokens)],atol=atol,rtol=atol)
    assert cache.tokens==prompt+out; sync(model)
    return dict(tokens=out,prefill_s=prefill,decode_s=time.perf_counter()-start,counts=counts)
