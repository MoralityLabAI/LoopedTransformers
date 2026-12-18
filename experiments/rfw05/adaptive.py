"""Secondary fresh-development H3 locator and learned soft-strength pilot; no confirmation."""
import argparse,json,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from gym import old,prev,episode,pre,proj,ridge,packet,FITS

ARMS=('plain','hard_true','fixed_half','soft_true','hard_cos','hard_learned','hard_precision','soft_learned')
SIGMA=torch.tensor([.12]*6+[.55]*6)


def marker(z,seed):
    t=prev.target_key(z);rng=torch.Generator().manual_seed(seed+50_000_000)
    return t+torch.randn(t.shape,generator=rng)*SIGMA


def choose(z,s,weight=None):
    i=torch.arange(len(s));keys=z['q'][i[:,None],z['reserved'].sort(-1).values]
    if weight is None:score=keys@s.unsqueeze(-1);score=score.squeeze(-1)
    else:score=-.5*((keys-s[:,None,:]).square()*weight).sum(-1)
    return keys[i,score.argmax(-1)],score


def init(m,z,dose):
    with torch.no_grad():
        w=pre(m,z,'plain');t,_,x=prev.geometry(z);base=m.readout(w,z['q']).argmax(-1);i=torch.arange(len(w));u=m.decode.weight[z['desired']]-m.decode.weight[base[i,z['idx']]]
        u=torch.where(u.norm(dim=-1,keepdim=True)>1e-8,u,m.decode.weight[z['desired']]);d=prev.edit(u,x,dose)
    return w,d,t


def advance(m,w,z,Q,alpha):
    # Same ordinary ridge candidate and cap, interpolate in its protected complement.
    for j in range(3,6):
        a=z['k'][:,j].mT;h=m.key_in(z['k'][:,j])+m.value(z['v'][:,j])
        for _ in range(m.loops):
            h=m.block(h+m.read((w@a).mT));e=(m.target(h).mT-w@a)*m.gate(h).sigmoid().mT
            b=(e@a.mT).norm(dim=(-2,-1),keepdim=True);d=old.cap(ridge(a,e),b);w=w+d+alpha*(d@Q-d)
    return w


def fit_parameters(m,fit,dose,steps):
    # Explicit designated-address cue supplied. Learned localization is not autonomous selection.
    precision=torch.zeros(12,requires_grad=True);opt=torch.optim.Adam([precision],lr=.06)
    for j in range(steps):
        seed=9_000_000+fit*1000+j;z=episode(seed,64,6,False);s=marker(z,seed);_,score=choose(z,s,precision.exp());target=(z['reserved'].sort(-1).values==z['idx'][:,None]).long().argmax(-1);l=F.cross_entropy(score,target);opt.zero_grad();l.backward();opt.step()
    strength=torch.zeros((),requires_grad=True);opt=torch.optim.Adam([strength],lr=.06)
    for j in range(steps):
        seed=10_000_000+fit*1000+j;z=episode(seed,16,6,False);w,d,t=init(m,z,dose);Q=proj(t.unsqueeze(-1));alpha=strength.sigmoid()
        with torch.no_grad():b=advance(m,w,z,Q,0.);bl=m.readout(b,z['q']);y=prev.labels(z,3);mask=y!=-100;mask[torch.arange(len(w)),z['idx']]=False
        a=advance(m,w,z,Q,alpha);f=advance(m,w+d,z,Q,alpha);p=m.readout(f,z['q']);kl=F.kl_div(p.log_softmax(-1),bl.softmax(-1),reduction='none').sum(-1)
        l=F.cross_entropy(prev.target_logits(m,a,t),z['orig'])+F.cross_entropy(prev.target_logits(m,f,t),z['desired'])+8*(kl*mask).sum()/mask.sum()
        opt.zero_grad();l.backward();opt.step()
    return precision.detach().exp(),float(strength.detach().sigmoid())


@torch.no_grad()
def audit(m,z,dose,root,precision,alpha):
    w,d,t=init(m,z,dose);Q=proj(t.unsqueeze(-1));s=marker(z,root);i=torch.arange(len(w));idx=z['idx'];y=prev.labels(z,3);other=y!=-100;other[i,idx]=False
    cos,_=choose(z,s);learned,_=choose(z,s,precision);oracle,_=choose(z,s,1/SIGMA.square())
    config={'plain':(t,0.),'hard_true':(t,1.),'fixed_half':(t,.5),'soft_true':(t,alpha),'hard_cos':(cos,1.),'hard_learned':(learned,1.),'hard_precision':(oracle,1.),'soft_learned':(learned,alpha)}
    baseline=m.readout(advance(m,w,z,Q,0.),z['q']).argmax(-1);initial=m.readout(w,z['q']).argmax(-1);edit_initial=m.readout(w+d,z['q']).argmax(-1);initial_flip=(initial[i,idx]==z['orig'])&(edit_initial[i,idx]==z['desired']);rows=[]
    for arm,(key,a) in config.items():
        q=proj(key.unsqueeze(-1));b=m.readout(advance(m,w,z,q,a),z['q']).argmax(-1);f=m.readout(advance(m,w+d,z,q,a),z['q']).argmax(-1);fl=(b[i,idx]==z['orig'])&(f[i,idx]==z['desired']);lost=((b==y)&other&(f!=y)).sum(-1);total=((baseline==y)&other&(f!=y)).sum(-1);correct=(key==t).all(-1);acc=((f==y)&other).sum(-1)
        for j in range(len(w)):rows.append(dict(root=root,case=j,arm=arm,alpha=a,localized=int(correct[j]),flip=int(fl[j]),initial_flip=int(initial_flip[j]),lost=int(lost[j]),total_lost=int(total[j]),den=int(other[j].sum()),other_correct=int(acc[j])))
    return rows


def run(parent,out,fit,steps=128,roots=64):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);meta=json.loads((parent/'meta.json').read_text());dose=next(x['dose'] for x in meta['completed'] if x['fit']==fit and x['writer']=='retention');ck=parent/f'{fit}_retention.pt'
    m=old.Writer('ridge',2);m.load_state_dict(torch.load(ck,weights_only=True));m.eval().requires_grad_(False);prec,alpha=fit_parameters(m,fit,dose,steps)
    (out/'meta.json').write_text(json.dumps(dict(fit=fit,steps=steps,roots=roots,precision=prec.tolist(),alpha=alpha,dose=dose,source_checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),stage='development_only',confirmation_authorized=False),indent=2)+'\n')
    with (out/'rows.jsonl').open('w') as f:
        for root in range(84000,84000+roots):
            z=episode(root,16,6)
            for r in audit(m,z,dose,root,prec,alpha):f.write(json.dumps(dict(fit=fit,**r),sort_keys=True)+'\n')
    print(fit,alpha,prec.tolist(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fit',type=int,choices=FITS,required=True);p.add_argument('--steps',type=int,default=128);p.add_argument('--roots',type=int,default=64);a=p.parse_args();run(a.parent,a.out,a.fit,a.steps,a.roots)
