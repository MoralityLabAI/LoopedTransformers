"""Research-only fixed-three-pass suffix intervention for pinned Inkling forward.
No cached decoding. Only final-token layer-17 output may be replaced, on visit 3.
The outer forward then uses that value in BOTH suffix input and appended block bank.
"""
from contextlib import ExitStack
import numpy as np
from campaign import signed

ARMS=('clean','zero','fixed','signed','signed_rms','sham','shuffled')


def candidate(x,arm,seed=0,coefficient=None):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or len(x)!=3 or not np.isfinite(x).all(): raise ValueError('three finite aligned exits required')
    a,b,c=x; v=c-b; z=signed(x)
    if arm in ('clean','zero'): return c.copy()
    if arm=='fixed': return c+.15*v
    if arm=='signed': return z
    if arm=='signed_rms':
        n=np.linalg.norm(z)
        return z*np.linalg.norm(c)/n if n>0 else c.copy()
    if arm=='sham':
        d=np.linalg.norm(z-c); q=np.random.default_rng(seed).normal(size=c.shape)
        return c+d*q/np.linalg.norm(q)
    if arm=='shuffled':
        if coefficient is None or not np.isfinite(coefficient) or not -.5<=coefficient<=2.: raise ValueError('supply frozen donor coefficient in [-.5,2]')
        return c+coefficient*v
    raise ValueError(arm)


class TerminalTrace:
    def __init__(self,decoder,arm='clean',width=2304,seed=0,coefficient=None):
        if arm not in ARMS: raise ValueError(arm)
        self.decoder=decoder; self.arm=arm; self.width=width; self.seed=seed; self.coefficient=coefficient
        self.states=[]; self.entries=0; self.suffix=0; self.expected=None; self.bank=None; self.realized=None
        self.stack=ExitStack()

    def before_model(self,module,args,kwargs):
        self.entries+=1
        if self.entries!=1 or kwargs.get('use_cache') is not False or kwargs.get('cache') is not None or kwargs.get('past_key_values') is not None:
            raise RuntimeError('one explicit cache-disabled forward required')

    def writer(self,module,args,output):
        import torch
        if not isinstance(output,torch.Tensor) or output.ndim!=3 or output.shape[0]!=1 or output.shape[1]<1 or output.shape[2]!=self.width:
            raise RuntimeError('unexpected writer contract')
        if len(self.states)>=3: raise RuntimeError('extra writer visit')
        self.states.append(output[0,-1].detach().double().cpu().clone().numpy())
        if len(self.states)<3: return None
        x=np.stack(self.states); z=candidate(x,self.arm,self.seed,self.coefficient)
        if not np.isfinite(z).all(): raise RuntimeError('nonfinite proposal')
        edit=torch.as_tensor(z,device=output.device,dtype=output.dtype)
        if not torch.isfinite(edit).all(): raise RuntimeError('nonfinite realized edit')
        self.expected=edit.detach().cpu().clone(); self.realized=float(np.linalg.norm(self.expected.double().numpy()-x[-1]))
        if torch.equal(edit,output[0,-1]): return None
        result=output.clone(); result[0,-1]=edit
        return result

    def before_suffix(self,module,args,kwargs):
        import torch
        self.suffix+=1
        if self.suffix!=1 or len(self.states)!=3 or len(args)<2 or kwargs.get('cache') is not None:
            raise RuntimeError('unexpected suffix visit or cache')
        h,bank=args[:2]
        if not torch.equal(h[0,-1].detach().cpu(),self.expected): raise RuntimeError('writer-to-suffix mismatch')
        self.bank=bank.detach().cpu().clone()

    def __enter__(self):
        try:
            self.stack.callback(self.decoder.register_forward_pre_hook(self.before_model,with_kwargs=True).remove)
            self.stack.callback(self.decoder.layers[17].register_forward_hook(self.writer).remove)
            self.stack.callback(self.decoder.layers[18].register_forward_pre_hook(self.before_suffix,with_kwargs=True).remove)
        except BaseException:
            self.stack.close(); raise
        return self

    def __exit__(self,*exc): self.stack.close()

    def verify(self):
        if self.entries!=1 or len(self.states)!=3 or self.suffix!=1 or self.bank is None: raise RuntimeError('incomplete trace')
        return dict(arm=self.arm,realized_dose=self.realized,states=np.stack(self.states))


def mock_test():
    import torch
    from torch import nn
    class Writer(nn.Module):
        def forward(self,x): return .6*x+1
    class Suffix(nn.Module):
        def forward(self,x,bank,**kw): return x+bank.sum(dim=-2)
    class Model(nn.Module):
        def __init__(self):
            super().__init__(); self.layers=nn.ModuleList([nn.Identity() for _ in range(17)]+[Writer(),Suffix()]); self.bank_after=None
        def forward(self,x,use_cache=False,cache=None):
            bank=x.unsqueeze(-2).clone()
            for _ in range(3): x=self.layers[17](x)
            y=self.layers[18](x,bank,cache=cache)
            self.bank_after=torch.cat((bank,x.unsqueeze(-2)),dim=-2)
            return y
    m=Model(); x=torch.arange(12.).reshape(1,3,4); raw=m(x,use_cache=False); clean_bank=m.bank_after.clone(); out={}
    for arm in ARMS:
        with TerminalTrace(m,arm,width=4,coefficient=.3) as tr: y=m(x,use_cache=False)
        info=tr.verify(); out[arm]=(y,info,tr.bank,m.bank_after.clone())
        assert torch.equal(raw[:,:-1],y[:,:-1]); assert torch.equal(clean_bank[:,:,:-1],m.bank_after[:,:,:-1]); assert torch.equal(clean_bank[:,:-1],m.bank_after[:,:-1])
        assert torch.equal(m.bank_after[0,-1,-1],tr.expected)
        assert not m._forward_pre_hooks and not m.layers[17]._forward_hooks and not m.layers[18]._forward_pre_hooks
    for a in ARMS:
        assert np.array_equal(out[a][1]['states'],out['clean'][1]['states']) and torch.equal(out[a][2],out['clean'][2])
    assert torch.equal(out['zero'][0],raw) and out['zero'][1]['realized_dose']==0
    assert out['signed'][1]['realized_dose']>0 and not torch.equal(out['signed'][0],raw)
    try:
        with TerminalTrace(m,width=4): m(x,use_cache=True)
        raise AssertionError('cache accepted')
    except RuntimeError: pass
    assert not m._forward_pre_hooks and not m.layers[17]._forward_hooks
    print('7 arms: zero parity, untouched raw writers, original bank, prefix, suffix delivery, cleanup and cache rejection passed')


if __name__=='__main__': mock_test()
