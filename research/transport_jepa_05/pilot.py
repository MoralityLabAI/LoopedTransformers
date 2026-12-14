"""TJ05: bounded development-only temporal regularization tournament."""
import argparse, hashlib, importlib.util, json, math, platform, statistics, time
from fractions import Fraction
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('tj02', HERE.parent/'transport_jepa_02'/'pilot.py')
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
SEEDS = tuple(range(301,307)); DIAG_SEEDS = tuple(range(391,395))
ARMS = tuple('AZBFRSELMH'); STEPS = tuple(range(50,301,50)); D_STEPS=(1,5,10,25,50)
MODES = dict(zip(ARMS, ('task','self','same','same','same','same','crossroot','l2','task','same')))
RATE = {'B':.02,'F':0.,'R':.2,'S':.002,'E':.02,'H':.02}
LR=.003; WD=.01

def save(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n');tmp.replace(path)

def matrix_weights(m):return [m.mix[0].weight,m.mix[2].weight]

def optimizers(m,arm,factor):
    if arm not in 'MH':return [torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD)]
    mu=matrix_weights(m);ids={id(t) for t in mu}
    return [torch.optim.Muon(mu,lr=LR*factor,weight_decay=WD,adjust_lr_fn='match_rms_adamw'),torch.optim.AdamW([t for t in m.parameters() if id(t) not in ids],lr=LR,weight_decay=WD)]

def batch(m,g):
    a,s=p.sample(g,p.BATCH);q=p.qdraw(g,p.BATCH);ap,sp=p.transport(a,s,q)
    y,yp=map(lambda x:torch.stack(x,1),(p.oracle(a,s),p.oracle(ap,sp)))
    h,hp=m(a,s),m(ap,sp)
    task=.5*(F.binary_cross_entropy_with_logits(m.logits(h),y)+F.binary_cross_entropy_with_logits(m.logits(hp),yp))
    return task,hp,(a,s,ap,sp,q)

def aux_loss(mode,hp,t,inputs):
    a,s,ap,sp,q=inputs
    if mode=='self':return torch.stack([F.mse_loss(z,z.detach()) for z in hp]).mean()
    if mode=='l2':return torch.stack([z.square().mean() for z in hp]).mean()
    with torch.no_grad():
        target=t(ap,sp) if mode=='same' else [p.gather(v,q) for v in t(a,s)]
        if mode=='crossroot':target=[v.roll(1,0) for v in target]
    return torch.stack([F.mse_loss(z,v) for z,v in zip(hp,target)]).mean()

def flatgrad(loss,params):
    return torch.cat([(g if g is not None else torch.zeros_like(t)).reshape(-1) for g,t in zip(torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True),params)])

def model_hash(m):
    h=hashlib.sha256()
    for name,x in m.state_dict().items():
        h.update(name.encode()+b'\0');h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def panel(m,data):
    _,_,_,sf,_,_,ap,sp,truth,_=data
    n=m(ap,sp)[-1];pred=m.logits(m.advance(n.repeat_interleave(p.CONT,0),sf))[:,-1]>0
    ok=(pred==truth).reshape(p.ROOTS,p.CONT,p.N)
    binary=bytes((ok.all(-1).long()*(2**torch.arange(p.CONT))).sum(-1).tolist()).hex()
    sv=torch.linalg.svdvals(n-n.mean(1,keepdim=True)).square();pr=sv/sv.sum(-1,keepdim=True).clamp_min(1e-12)
    return dict(binary=binary,accuracy=float(ok.all(-1).float().mean()),bits=float(ok.float().mean()),variance=float(n.var(1,unbiased=False).mean()),rank=float((-(pr*pr.clamp_min(1e-12).log()).sum(-1)).exp().mean()))

def shadow_calibration():
    rows=[]
    for seed in DIAG_SEEDS:
        torch.manual_seed(seed);m=p.Mixer();opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD)
        matrices=matrix_weights(m);ash=[torch.nn.Parameter(w.detach().clone()) for w in matrices];msh=[torch.nn.Parameter(w.detach().clone()) for w in matrices]
        ao=torch.optim.AdamW(ash,lr=LR,weight_decay=WD);mo=torch.optim.Muon(msh,lr=LR,weight_decay=WD,adjust_lr_fn='match_rms_adamw')
        g=torch.Generator().manual_seed(31000+seed)
        for step in range(1,51):
            opt.zero_grad();task,_,_=batch(m,g);task.backward()
            with torch.no_grad():
                for w,u,v in zip(matrices,ash,msh):
                    u.copy_(w);v.copy_(w);u.grad=w.grad.clone();v.grad=w.grad.clone()
            ao.step();mo.step()
            if step in D_STEPS:
                with torch.no_grad():
                    for j,(w,u,v) in enumerate(zip(matrices,ash,msh)):
                        # Remove the decoupled decay applied at the base LR. Muon adjusted LR affects gradient step only.
                        base=w*(1-LR*WD);da=u-base;dm=v-base
                        ra=float(da.square().mean().sqrt());rm=float(dm.square().mean().sqrt())
                        assert ra>0 and rm>0
                        rows.append(dict(seed=seed,step=step,matrix=j,adam_rms=ra,muon_rms=rm,ratio=rm/ra,cos=float(F.cosine_similarity(da.flatten(),dm.flatten(),dim=0)),adam_shadow_maxerr=None))
            opt.step()
            if step in D_STEPS:
                with torch.no_grad():
                    for j,(w,u) in enumerate(zip(matrices,ash)):
                        err=float((w-u).abs().max());rows[-2+j]['adam_shadow_maxerr']=err;assert err<1e-7
    med=statistics.median(r['ratio'] for r in rows);factor=min(10.,max(.1,1/med))
    return dict(seeds=DIAG_SEEDS,steps=D_STEPS,rows=rows,median_ratio=med,lr_factor=factor,muon_lr=LR*factor)

def train(seed,arm,panels,factor):
    torch.manual_seed(seed);m,t=p.Mixer(),p.Mixer();t.load_state_dict(m.state_dict());t.requires_grad_(False)
    mode=MODES[arm];opts=optimizers(m,arm,factor);g=torch.Generator().manual_seed(31000+seed);params=tuple(m.parameters());weight=1.;cost=0.;start=time.perf_counter();diags=[]
    for step in range(1,301):
        tick=time.perf_counter();task,hp,inputs=batch(m,g);aux=aux_loss(mode,hp,t,inputs) if mode!='task' else None;cost+=time.perf_counter()-tick
        if step==1 and mode=='l2':
            weight=float(flatgrad(aux_loss('aligned',hp,t,inputs),params).norm()/flatgrad(aux,params).norm().clamp_min(1e-12))
        if step==1 or step in STEPS:
            u=flatgrad(task,params);v=flatgrad(weight*aux,params) if aux is not None else None
            lag=math.sqrt(sum(float((x.detach()-z).square().sum()) for x,z in zip(m.parameters(),t.parameters()))/sum(x.numel() for x in params)) if arm in RATE else None
            diags.append(dict(step=step,task_loss=float(task.detach()),aux_loss=float(aux.detach()) if aux is not None else None,task_grad=float(u.norm()),aux_grad=float(v.norm()) if v is not None else None,cos=float(F.cosine_similarity(u,v,dim=0)) if v is not None else None,lag=lag))
        tick=time.perf_counter()
        for o in opts:o.zero_grad()
        (task+weight*aux if aux is not None else task).backward()
        for o in opts:o.step()
        if arm in RATE:
            with torch.no_grad():
                for d,x in zip(t.parameters(),m.parameters()):d.lerp_(x,RATE[arm])
        cost+=time.perf_counter()-tick
        if step in STEPS:
            m.eval();scores={k:panel(m,v) for k,v in panels.items()};m.train()
            yield dict(seed=seed,arm=arm,step=step,weight=weight,train_seconds=cost,fit_seconds=time.perf_counter()-start,diag=diags[:],model_sha256=model_hash(m),**scores)

def checks():
    p.checks();assert set(SEEDS).isdisjoint(DIAG_SEEDS)
    starts=[900001+1000*i+j for i in range(len(SEEDS)) for j in (0,500)];assert all(y-x>=p.ROOTS for x,y in zip(starts,starts[1:]))
    m=p.Mixer();g=torch.Generator().manual_seed(18);task,hp,inputs=batch(m,g)
    assert flatgrad(aux_loss('self',hp,m,inputs),tuple(m.parameters())).count_nonzero()==0
    assert sum(x.numel() for x in m.parameters())==8641
    opts=optimizers(m,'M',1);ids=[id(t) for o in opts for group in o.param_groups for t in group['params']];assert sorted(ids)==sorted(id(t) for t in m.parameters())
    assert set(id(t) for t in opts[0].param_groups[0]['params'])=={id(t) for t in matrix_weights(m)}

def summarize(rows):
    by={(r['seed'],r['arm'],r['step']):r for r in rows};seeds=[s for s in SEEDS if all((s,a,k) in by for a in ARMS for k in STEPS)]
    out=dict(complete_seeds=seeds,arms={});den=p.ROOTS*p.CONT
    if not seeds:return out,None
    mean=statistics.mean
    for a in ARMS:
        finals=[by[s,a,300] for s in seeds];times=[];events=[]
        for s in seeds:
            hits=[k for k in STEPS if by[s,a,k]['cal']['accuracy']>=.5];times.append(min(hits) if hits else 300);events.append(bool(hits))
        out['arms'][a]=dict(mode=MODES[a],native=[mean([by[s,a,k]['dev']['accuracy'] for s in seeds]) for k in STEPS],final_by_seed=[r['dev']['accuracy'] for r in finals],threshold_times=times,threshold_events=events,restricted_mean_steps=mean(times),training_seconds=mean(r['train_seconds'] for r in finals),final_variance=mean(r['dev']['variance'] for r in finals),final_rank=mean(r['dev']['rank'] for r in finals),final_lag=mean(r['diag'][-1]['lag'] for r in finals) if a in RATE else None,final_cos=mean(r['diag'][-1]['cos'] for r in finals) if a!='A' and a!='M' else None)
    cnt=lambda s,a:sum(v.bit_count() for v in bytes.fromhex(by[s,a,300]['dev']['binary']))
    eff=[cnt(s,'B')-cnt(s,'F') for s in seeds];shams=[[cnt(s,a)-cnt(s,'F') for a in 'EL'] for s in seeds]
    out.update(primary=mean(eff)/den,primary_by_seed=[v/den for v in eff],sham_by_seed=[[v/den for v in x] for x in shams],sham_mean=[mean(x[i] for x in shams)/den for i in range(2)],self_hash_matches=sum(by[s,'A',k]['model_sha256']==by[s,'Z',k]['model_sha256'] for s in seeds for k in STEPS),self_hash_total=len(seeds)*len(STEPS),self_grad_zero=all(d['aux_grad']==0 for s in seeds for d in by[s,'Z',300]['diag']))
    spec=dict(schema_version=1,experiment_id='TRANSPORT-JEPA-05',independent_unit='paired fit seed with disjoint sampled development panels',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution=str(Fraction(1,den)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(s),paired_effect=str(Fraction(e,den)),sham_effects=[str(Fraction(n,den)) for n in ns]) for s,e,ns in zip(seeds,eff,shams)])
    return out,spec

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checks-only',action='store_true');ap.add_argument('--calibrate-only',action='store_true');ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);checks()
    if args.checks_only:print('13 structural assertion statements passed');return
    if args.calibrate_only:
        d=shadow_calibration();save(HERE/'muon_calibration.json',d);print('frozen muon lr',d['muon_lr'],flush=True);return
    calibration=json.loads((HERE/'muon_calibration.json').read_text());factor=calibration['lr_factor'];rows=[];partial=HERE/'partial.json'
    if args.resume and partial.exists():rows=json.loads(partial.read_text())
    for i,s in enumerate(SEEDS):
        panels={k:p.problem(900001+1000*i+j) for k,j in [('cal',0),('dev',500)]}
        for a in ARMS:
            if any(r['seed']==s and r['arm']==a and r['step']==300 for r in rows):continue
            rows=[r for r in rows if not(r['seed']==s and r['arm']==a)]
            for r in train(s,a,panels,factor):rows.append(r);save(partial,rows)
            print(s,a,r['dev']['accuracy'],flush=True)
        summary,reg=summarize(rows);save(HERE/'receipt.json',dict(experiment='TRANSPORT-JEPA-05',evidence='development_only',python=platform.python_version(),torch=str(torch.__version__),seeds=SEEDS,arms=ARMS,steps=STEPS,roots=p.ROOTS,continuations=p.CONT,muon_calibration=calibration,summary=summary,rows=rows))
        if reg:save(HERE/'preflight.json',reg)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
