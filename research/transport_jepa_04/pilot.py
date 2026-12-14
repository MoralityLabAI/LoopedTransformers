"""Development objective tournament, retaining exact paired outcomes and cost."""
import argparse,json,platform,sys,time,math,hashlib
from pathlib import Path
from fractions import Fraction
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'transport_jepa_02'))
import pilot as p
SEEDS=(201,202,203,204); ARMS=tuple('ABCDEFGH'); STEPS=tuple(range(50,301,50)); CAL,DEV=860001,870001
MODES=dict(zip(ARMS,('task','same','aligned','deranged','crossroot','l2','task','same')))

def checks():
    p.checks()
    assert CAL+p.ROOTS<DEV and CAL>850001+p.ROOTS
    g=torch.Generator().manual_seed(18); a,s=p.sample(g,64);q=p.qdraw(g,64);ap,sp=p.transport(a,s,q)
    assert not (q==q.roll(1,1)).any()
    z=torch.randn(64,p.N,p.D,generator=g); u=p.gather(z,q)
    assert torch.equal(u.roll(1,0).roll(-1,0),u)
    assert torch.allclose(u.roll(1,0).square().sum(),u.square().sum())
    m=p.Mixer(); opts=optimizers(m,'G'); ids=[id(t) for o in opts for group in o.param_groups for t in group['params']]
    assert sorted(ids)==sorted(id(t) for t in m.parameters())
    assert set(id(t) for t in opts[0].param_groups[0]['params'])=={id(m.mix[0].weight),id(m.mix[2].weight)}

def optimizers(m,arm):
    if arm not in 'GH':return [torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)]
    mu=[m.mix[0].weight,m.mix[2].weight]; ids={id(t) for t in mu}
    return [torch.optim.Muon(mu,lr=.003,weight_decay=.01,adjust_lr_fn='match_rms_adamw'),torch.optim.AdamW([t for t in m.parameters() if id(t) not in ids],lr=.003,weight_decay=.01)]

def flatgrad(loss,params):
    return torch.cat([(g if g is not None else torch.zeros_like(t)).reshape(-1) for g,t in zip(torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True),params)])

def aux_loss(mode,hp,t,a,s,ap,sp,q):
    if mode=='l2':return torch.stack([z.square().mean() for z in hp]).mean()
    with torch.no_grad():
        target=t(ap,sp) if mode=='same' else t(a,s)
        if mode!='same':target=[p.gather(v,q.roll(1,1) if mode=='deranged' else q) for v in target]
        if mode=='crossroot':target=[v.roll(1,0) for v in target]
    return torch.stack([F.mse_loss(z,v) for z,v in zip(hp,target)]).mean()

@torch.no_grad()
def panel(m,data):
    a,s,q,sf,other,os,ap,sp,truth,_=data
    n=m(ap,sp)[-1];pred=m.logits(m.advance(n.repeat_interleave(p.CONT,0),sf))[:,-1]>0
    ok=(pred==truth).reshape(p.ROOTS,p.CONT,p.N)
    binary=bytes((ok.all(-1).long()*(2**torch.arange(p.CONT))).sum(-1).tolist()).hex()
    sv=torch.linalg.svdvals(n-n.mean(1,keepdim=True)).square();pr=sv/sv.sum(-1,keepdim=True).clamp_min(1e-12)
    return dict(binary=binary,accuracy=float(ok.all(-1).float().mean()),bits=float(ok.float().mean()),variance=float(n.var(1,unbiased=False).mean()),rank=float((-(pr*pr.clamp_min(1e-12).log()).sum(-1)).exp().mean()))

def train(seed,arm,panels):
    torch.manual_seed(seed); m,t=p.Mixer(),p.Mixer();t.load_state_dict(m.state_dict());t.requires_grad_(False)
    mode=MODES[arm];opts=optimizers(m,arm);g=torch.Generator().manual_seed(21000+seed);params=tuple(m.parameters())
    cost=0.;weight=1.;start=time.perf_counter();diags=[]
    for step in range(1,301):
        tick=time.perf_counter();a,s=p.sample(g,p.BATCH);q=p.qdraw(g,p.BATCH);ap,sp=p.transport(a,s,q)
        y,yp=map(lambda x:torch.stack(x,1),(p.oracle(a,s),p.oracle(ap,sp)))
        h,hp=m(a,s),m(ap,sp)
        task=.5*(F.binary_cross_entropy_with_logits(m.logits(h),y)+F.binary_cross_entropy_with_logits(m.logits(hp),yp))
        aux=aux_loss(mode,hp,t,a,s,ap,sp,q) if mode!='task' else None
        cost+=time.perf_counter()-tick
        if step==1 and mode=='l2':
            weight=float(flatgrad(aux_loss('aligned',hp,t,a,s,ap,sp,q),params).norm()/flatgrad(aux,params).norm().clamp_min(1e-12))
        if step==1 or step in STEPS:
            u=flatgrad(task,params);v=flatgrad(weight*aux,params) if aux is not None else None
            diags.append(dict(step=step,task_loss=float(task.detach()),aux_loss=float(aux.detach()) if aux is not None else None,task_grad=float(u.norm()),aux_grad=float(v.norm()) if v is not None else None,cos=float(F.cosine_similarity(u,v,dim=0)) if v is not None else None))
        tick=time.perf_counter()
        for o in opts:o.zero_grad()
        (task+weight*aux if aux is not None else task).backward()
        for o in opts:o.step()
        if mode not in ('task','l2'):
            with torch.no_grad():
                for d,x in zip(t.parameters(),m.parameters()):d.lerp_(x,.02)
        cost+=time.perf_counter()-tick
        if step in STEPS:
            m.eval();scores={k:panel(m,v) for k,v in panels.items()};m.train()
            yield dict(seed=seed,arm=arm,step=step,weight=weight,train_seconds=cost,fit_seconds=time.perf_counter()-start,diag=diags[:],**scores)

def summarize(rows):
    by={(r['seed'],r['arm'],r['step']):r for r in rows}; seeds=[s for s in SEEDS if all((s,a,k) in by for a in ARMS for k in STEPS)]
    out=dict(complete_seeds=seeds,arms={});den=p.ROOTS*p.CONT
    if not seeds:return out,None
    mean=lambda xs:sum(xs)/len(xs)
    for a in ARMS:
        finals=[by[s,a,300] for s in seeds]; times=[];events=[]
        for s in seeds:
            cross=[k for k in STEPS if by[s,a,k]['cal']['accuracy']>=.5];times.append(min(cross) if cross else 300);events.append(bool(cross))
        out['arms'][a]=dict(mode=MODES[a],native=[mean([by[s,a,k]['dev']['accuracy'] for s in seeds]) for k in STEPS],final_by_seed=[r['dev']['accuracy'] for r in finals],threshold_times=times,threshold_events=events,restricted_mean_steps=mean(times),training_seconds=mean([r['train_seconds'] for r in finals]),final_variance=mean([r['dev']['variance'] for r in finals]),final_rank=mean([r['dev']['rank'] for r in finals]),final_cos=mean([r['diag'][-1]['cos'] for r in finals]) if finals[0]['diag'][-1]['cos'] is not None else None)
    cnt=lambda s,a:sum(v.bit_count() for v in bytes.fromhex(by[s,a,300]['dev']['binary']))
    effects=[cnt(s,'B')-cnt(s,'A') for s in seeds];shams=[cnt(s,'E')-cnt(s,'A') for s in seeds]
    out.update(primary=mean(effects)/den,sham_mean=mean(shams)/den,primary_by_seed=[v/den for v in effects],sham_by_seed=[v/den for v in shams],seed_resolution=1/den)
    spec=dict(schema_version=1,experiment_id='TRANSPORT-JEPA-04',independent_unit='paired fit seed conditional on common development panel',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution=str(Fraction(1,den)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(s),paired_effect=str(Fraction(e,den)),sham_effects=[str(Fraction(n,den))]) for s,e,n in zip(seeds,effects,shams)])
    return out,spec

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checks-only',action='store_true');ap.add_argument('--summarize',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);checks()
    if args.checks_only:print('13 assertion statements passed');return
    rows=[];path=Path('partial.json');panels={k:p.problem(v) for k,v in [('cal',CAL),('dev',DEV)]}
    if args.summarize:rows=json.loads(path.read_text())
    else:
        for s in SEEDS:
            for a in ARMS:
                for r in train(s,a,panels):
                    rows.append(r);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows,separators=(',',':'))+'\n');tmp.replace(path);print(s,a,r['step'],r['dev']['accuracy'],flush=True)
    summary,spec=summarize(rows)
    receipt=dict(experiment='TRANSPORT-JEPA-04',evidence='development_only',python=platform.python_version(),torch=str(torch.__version__),seeds=SEEDS,arms=ARMS,steps=STEPS,cal=CAL,dev=DEV,roots=p.ROOTS,continuations=p.CONT,summary=summary,rows=rows)
    Path('receipt.json').write_text(json.dumps(receipt,sort_keys=True,separators=(',',':'))+'\n')
    if spec:Path('preflight.json').write_text(json.dumps(spec,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
