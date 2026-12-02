"""LRES11: matched-dose, per-token/per-stream message interventions.
Native integration remains unqualified. Reuses the LRES10 reader contract.
"""
import math
import torch
from native_hooks import ReaderIntervention, CORE, rms

MODES = ('plain', 'bank_scale', 'post_scale', 'history_rotate', 'sham_rotate')


def rotate(x, direction, dose):
    """Return fixed-norm edit at chord distance dose*||x||, where possible.

    Zero or degenerate tangent vectors use identity; report eligibility.
    Compute in FP32 and cast once, so BF16 realized doses are approximate.
    """
    if not math.isfinite(dose) or not 0 <= dose < 1:
        raise ValueError('dose must be in [0,1)')
    m = x.float(); v = direction.float()
    n = m.norm(dim=-1, keepdim=True)
    unit = m / n.clamp_min(1e-12)
    tangent = v - (v * unit).sum(-1, keepdim=True)*unit
    tangent = tangent - (tangent * unit).sum(-1, keepdim=True)*unit
    tn = tangent.norm(dim=-1, keepdim=True)
    eligible = (n > 1e-8) & (tn > 1e-6*v.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    c = 1 - dose*dose/2
    s = dose*math.sqrt(1-dose*dose/4)
    y = c*m + s*n*tangent/tn.clamp_min(1e-12)
    return torch.where(eligible, y, m).to(x.dtype), eligible.squeeze(-1)


class MatchedReader(ReaderIntervention):
    """Dose is a relative L2 chord, not a multiplicative beta.
    History direction uses the previous pass's delivered message for the same reader.
    Sham uses a deterministic sign/permutation of that history, independent of labels.
    """
    def __init__(self, decoder, depth, mode='plain', beta=0., start_pass=4, capture=True):
        if mode not in MODES or not math.isfinite(beta) or not 0<=beta<1:
            raise ValueError('invalid matched arm')
        self.arm, self.dose = mode, beta
        super().__init__(decoder, depth, 'bank_scale' if mode=='bank_scale' else 'plain',
                         1-beta if mode=='bank_scale' else 1., start_pass, capture)

    history_limit_bytes = 128 * 1024**2

    def begin(self,module,args,kwargs):
        super().begin(module,args,kwargs)
        self.history={};self.dose_trace=[];self.first_messages={}

    def after(self,module,args,output):
        if tuple(output.shape)!=(*args[1].shape[:2],4,args[1].shape[-1]):
            raise RuntimeError('unexpected Q/K/V/MoE layout')
        visit=(self.calls-1)//CORE+2;local=(self.calls-1)%CORE
        previous=self.history.get(local)
        edited=output; eligible=torch.ones(output.shape[:-1],device=output.device,dtype=torch.bool)
        if self.active and self.dose and self.arm in ('post_scale','history_rotate','sham_rotate'):
            if self.arm=='post_scale':
                edited=(output.float()*(1-self.dose)).to(output.dtype)
            else:
                if previous is None or previous.shape!=output.shape:raise RuntimeError('missing aligned previous message')
                direction=previous.float()-output.float()
                if self.arm=='sham_rotate':
                    sign=1-2*(torch.arange(output.shape[-1],device=output.device)%2)
                    direction=direction.roll(1,-1)*sign
                edited,eligible=rotate(output,direction,self.dose)
        if self.arm in ('history_rotate','sham_rotate'):
            if CORE*edited.numel()*edited.element_size()>self.history_limit_bytes:
                raise RuntimeError('history storage exceeds 128 MiB cap')
            self.history[local]=edited.detach().clone()
        if self.capture and self.event is not None:
            self.event.update(raw_message_rms=float(rms(output[:,-1]).mean()),delivered_message_rms=float(rms(edited[:,-1]).mean()))
        if self.capture and self.active:
            if visit == self.start_pass:
                self.first_messages[local]=edited[:,-1].detach().float().cpu().clone()
            original=output.float(); changed=edited.float(); n=original.norm(dim=-1)
            valid=(n>1e-8)&eligible
            den=n.clamp_min(1e-12); displacement=(changed-original).norm(dim=-1)/den
            norm_ratio=changed.norm(dim=-1)/den
            self.dose_trace.append(dict(pass_number=visit,layer=local,n_vectors=int(valid.numel()),eligible=int(valid.sum()),
                mean_dose=float(displacement[valid].mean()) if valid.any() else None,
                max_dose_error=float((displacement[valid]-self.dose).abs().max()) if valid.any() and self.arm in ('post_scale','history_rotate','sham_rotate') else None,
                mean_norm_ratio=float(norm_ratio[valid].mean()) if valid.any() else None,
                max_norm_error=float((norm_ratio[valid]-1).abs().max()) if valid.any() else None))
        return edited if edited is not output else None
