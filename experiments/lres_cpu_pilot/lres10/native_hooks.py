"""LRES10: isolated Inkling message-reader interventions; cache-free only.
Requires the pinned reader contract: 12 calls/pass, bank2 [B,S,1,H],
bank3 [B,S,H], delivered Q/K/V/MoE [B,S,4,H]. No weight edits.
"""
from contextlib import ExitStack
import math
import torch

CORE=12
WRITER=17
MODES=('plain','bank_scale','bank_delta','message_scale','message_cap')

def rms(x):
    return x.float().square().mean(-1,keepdim=True).sqrt()

def rel(a,b):
    return float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-12))

class ReaderIntervention:
    def __init__(self,decoder,depth,mode='plain',beta=1.,start_pass=4,capture=True):
        if mode not in MODES or not 2<=depth<=8 or not 3<=start_pass<=8 or not math.isfinite(beta) or not 0<beta<=2:
            raise ValueError('invalid intervention')
        self.decoder,self.depth,self.mode,self.beta,self.start_pass,self.capture=decoder,depth,mode,beta,start_pass,capture
        self.handles=ExitStack();self.trace=[];self.completed=0

    def __enter__(self):
        d=self.decoder
        if len(d.layers)!=24:raise RuntimeError('expected 24 physical layers')
        try:
            self.handles.callback(d.register_forward_pre_hook(self.begin,with_kwargs=True).remove)
            self.handles.callback(d.register_forward_hook(self.end).remove)
            self.handles.callback(d.layers[WRITER].register_forward_hook(self.writer).remove)
            self.handles.callback(d.message_input.register_forward_pre_hook(self.before).remove)
            self.handles.callback(d.message_input.register_forward_hook(self.after).remove)
        except BaseException:
            self.handles.close();raise
        return self

    def __exit__(self,*exc):self.handles.close()

    def begin(self,module,args,kwargs):
        if kwargs.get('use_cache') is not False or kwargs.get('past_key_values') is not None:
            raise RuntimeError('explicit cache-free forward required')
        self.calls=self.writers=0;self.previous=self.current=self.last_writer=None;self.reference={};self.active=False;self.trace=[];self.writer_vectors=[]

    def writer(self,module,args,output):
        if not isinstance(output,torch.Tensor) or output.ndim!=3:raise RuntimeError('unexpected writer output')
        self.writers+=1;self.last_writer=output.detach()
        if self.capture:
            self.trace.append(dict(event='writer',visit=self.writers,rms=float(rms(output[:,-1]).mean())))
            self.writer_vectors.append(output[:,-1].detach().float().cpu().clone())

    def before(self,module,args):
        b2,b3,index=args;local=self.calls%CORE;visit=self.calls//CORE+2
        if index!=local or b3.ndim!=3 or tuple(b2.shape)!=(*b3.shape[:2],1,b3.shape[-1]):raise RuntimeError('unexpected reader order or banks')
        if local==0:
            if self.writers!=visit-1 or self.last_writer is None or not torch.equal(b3,self.last_writer):raise RuntimeError('previous writer/bank mismatch')
            self.previous,self.current=self.current,b3.detach()
        elif b3.data_ptr()!=self.current.data_ptr() or not torch.equal(b3,self.current):
            raise RuntimeError('raw reader bank changed within a pass')
        self.active=visit>=self.start_pass;self.calls+=1;self.event=None
        patched=b3
        if self.active and self.beta!=1.:
            if self.mode=='bank_scale':patched=(b3.float()*self.beta).to(b3.dtype)
            elif self.mode=='bank_delta':
                if self.previous is None:raise RuntimeError('missing earlier bank')
                patched=(self.previous.float()+self.beta*(b3.float()-self.previous.float())).to(b3.dtype)
        if self.capture and local==0:
            self.event=dict(event='reader',pass_number=visit,raw_bank_rms=float(rms(b3[:,-1]).mean()),bank_edit_rel=rel(b3[:,-1],patched[:,-1]));self.trace.append(self.event)
        return (b2,patched,index) if patched is not b3 else None

    def after(self,module,args,output):
        if tuple(output.shape)!=(*args[1].shape[:2],4,args[1].shape[-1]):raise RuntimeError('unexpected message layout')
        visit=(self.calls-1)//CORE+2;local=(self.calls-1)%CORE;delivered=output
        if visit==self.start_pass-1 and self.mode=='message_cap':self.reference[local]=rms(output)
        if self.active:
            if self.mode=='message_scale' and self.beta!=1.:delivered=(output.float()*self.beta).to(output.dtype)
            elif self.mode=='message_cap':
                ref=self.reference.get(local)
                if ref is None:raise RuntimeError('missing reference message norm')
                delivered=(output.float()*(self.beta*ref/rms(output).clamp_min(1e-12)).clamp(max=1.)).to(output.dtype)
        if self.event is not None:
            self.event.update(raw_message_rms=float(rms(output[:,-1]).mean()),delivered_message_rms=float(rms(delivered[:,-1]).mean()),message_edit_rel=rel(output[:,-1],delivered[:,-1]))
        return delivered if delivered is not output else None

    def end(self,module,args,output):
        if self.calls!=(self.depth-1)*CORE or self.writers!=self.depth:raise RuntimeError('incomplete reader/writer trace')
        self.completed+=1
