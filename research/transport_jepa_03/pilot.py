"""Development-only learning curves; imports unchanged predecessor model."""
import sys,json,argparse,platform
from pathlib import Path
from fractions import Fraction
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'transport_jepa_02'))
import pilot as p
SEEDS=tuple(range(101,107)); STEPS=(100,200,300); CAL,DEV=840001,850001
KEYS=('native','correct','wrong','wrong2','independent','zero')
R,C=p.ROOTS,p.CONT
@torch.no_grad()
def panel(m,data):
    a,s,q,sf,other,os,ap,sp,truth,_=data
    orig,recv=m(a,s),m(ap,sp);d,n=orig[-1],recv[-1]
    states=(n,p.gather(d,q),p.gather(d,q.roll(1,1)),p.gather(d,q.roll(2,1)),p.gather(m(other,os)[-1],q),torch.zeros_like(n))
    out={};bits={}
    for k,z in zip(KEYS,states):
        pred=m.logits(m.advance(z.repeat_interleave(C,0),sf))[:,-1]>0
        ok=(pred==truth).reshape(R,C,p.N)
        out[k]=bytes((ok.all(-1).long()*(2**torch.arange(C))).sum(-1).tolist()).hex()
        bits[k]=float(ok.float().mean())
    sv=torch.linalg.svdvals(n-n.mean(1,keepdim=True)).square(); pr=sv/sv.sum(-1,keepdim=True).clamp_min(1e-12)
    return {'binary':out,'bits':bits,'variance':float(n.var(1,unbiased=False).mean()),'rank':float((-(pr*pr.clamp_min(1e-12).log()).sum(-1)).exp().mean()),'norm':float(n.flatten(1).norm(dim=1).mean()),'depth_mse':[float((r-p.gather(d,q)).square().mean()) for d,r in zip(orig,recv)]}
def counts(row,key):return [v.bit_count() for v in bytes.fromhex(row['binary'][key])]
def acc(row,key):return sum(counts(row,key))/(R*C)
def train(seed,arm,panels):
    torch.manual_seed(seed);m,t=p.Mixer(),p.Mixer();t.load_state_dict(m.state_dict());t.requires_grad_(False)
    opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(21000+seed)
    for step in range(1,STEPS[-1]+1):
        a,s=p.sample(g,p.BATCH);q=p.qdraw(g,p.BATCH);ap,sp=p.transport(a,s,q)
        y,yp=map(lambda x:torch.stack(x,1),(p.oracle(a,s),p.oracle(ap,sp)))
        h,hp=m(a,s),m(ap,sp)
        with torch.no_grad():target=t(a,s)
        align=q.roll(1,1) if arm=='shuffled' else q
        aux=torch.stack([F.mse_loss(z,p.gather(v,align)) for z,v in zip(hp,target)]).mean()
        loss=.5*(F.binary_cross_entropy_with_logits(m.logits(h),y)+F.binary_cross_entropy_with_logits(m.logits(hp),yp))+(0 if arm=='task' else 1)*aux
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            for dst,src in zip(t.parameters(),m.parameters()):dst.lerp_(src,.02)
        if step in STEPS:
            m.eval();yield {'seed':seed,'arm':arm,'step':step,**{k:panel(m,v) for k,v in panels.items()}};m.train()
def summarize(rows):
    by={(x['seed'],x['arm'],x['step']):x for x in rows};seeds=[s for s in SEEDS if all((s,a,k) in by for a in p.ARMS for k in STEPS)]
    out={'complete_seeds':seeds,'learning':{},'matches':[]};pairs=[]
    if not seeds:return out,None
    for arm in p.ARMS:
        out['learning'][arm]={str(k):{'native':sum(acc(by[s,arm,k]['dev'],'native') for s in seeds)/len(seeds),'correct':sum(acc(by[s,arm,k]['dev'],'correct') for s in seeds)/len(seeds),'cal_ge30':sum(acc(by[s,arm,k]['cal'],'native')>=.30 for s in seeds),'native_by_seed':[acc(by[s,arm,k]['dev'],'native') for s in seeds]} for k in STEPS}
    for s in seeds:
        cand=[]
        for i in STEPS:
            for j in STEPS:
                a,b=by[s,'aligned',i],by[s,'shuffled',j];x,y=sum(counts(a['cal'],'native')),sum(counts(b['cal'],'native'));n=R*C
                if 4*min(x,y)>=n and 20*abs(x-y)<=n:cand.append(((abs(x-y),abs(10*(x+y)-7*n),i+j,i,j),a,b))
        if cand:
            _,a,b=min(cand,key=lambda x:x[0]);pairs.append((a,b));out['matches'].append({'seed':s,'steps':[a['step'],b['step']],'cal_native':[acc(x['cal'],'native') for x in (a,b)],**{'dev_'+k:[acc(x['dev'],k) for x in (a,b)] for k in KEYS}})
    if not pairs:return out,None
    den=len(pairs)*C
    def interaction(k,l):
        return [sum(counts(a['dev'],k)[i]-counts(a['dev'],l)[i]-counts(b['dev'],k)[i]+counts(b['dev'],l)[i] for a,b in pairs) for i in range(R)]
    e=interaction('correct','wrong');sh=interaction('wrong','wrong2');na=interaction('correct','native')
    out.update(primary=sum(e)/(R*den),sham_mean=sum(sh)/(R*den),sham_max=max(map(abs,sh))/den,correct_minus_native=sum(na)/(R*den),native_mismatch=sum(acc(a['dev'],'native')-acc(b['dev'],'native') for a,b in pairs)/len(pairs),denominator=den,primary_numerators=e,sham_numerators=sh,native_numerators=na)
    spec={'schema_version':1,'experiment_id':'TRANSPORT-JEPA-03','independent_unit':'prefix root conditional on matched fitted models','alpha':'0.05','scientific_min_effect':'0.05','target_effect':'0.10','measurement_resolution':str(Fraction(1,2*den)),'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':1,'confirm_units_planned':128,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':[{'unit_id':str(DEV+i),'paired_effect':str(Fraction(a,2*den)),'sham_effects':[str(Fraction(b,2*den))]} for i,(a,b) in enumerate(zip(e,sh))]}
    return out,spec
def checks():
    p.checks();g=torch.Generator().manual_seed(303);q=p.qdraw(g,128);assert not(q==q.roll(2,1)).any();assert not(q.roll(1,1)==q.roll(2,1)).any()
    h=torch.randn(128,p.N,p.D,generator=g);assert torch.allclose(p.gather(h,q).flatten(1).norm(dim=1),p.gather(h,q.roll(2,1)).flatten(1).norm(dim=1));assert CAL+R<DEV

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checks-only',action='store_true');ap.add_argument('--summarize-partial',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);checks()
    if args.checks_only:print('11 assertion statements passed');return
    panels={k:p.problem(v) for k,v in [('cal',CAL),('dev',DEV)]};path=Path('partial.json');rows=[]
    if args.summarize_partial:rows=json.loads(path.read_text())
    else:
        for seed in SEEDS:
            for arm in p.ARMS:
                for row in train(seed,arm,panels):
                    rows.append(row);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows,separators=(',',':'))+'\n');tmp.replace(path);print(seed,arm,row['step'],flush=True)
    out,spec=summarize(rows)
    result={'experiment':'TRANSPORT-JEPA-03','evidence':'development_only','python':platform.python_version(),'torch':str(torch.__version__),'seeds':SEEDS,'steps':STEPS,'roots':R,'continuations':C,'cal':CAL,'dev':DEV,'summary':out,'rows':rows,'oracle':{k:{kk:p.avg(vv) for kk,vv in v[-1].items()} for k,v in panels.items()}}
    Path('receipt.json').write_text(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n')
    if spec:Path('preflight.json').write_text(json.dumps(spec,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if not k.endswith('numerators')},indent=2))
if __name__=='__main__':main()
