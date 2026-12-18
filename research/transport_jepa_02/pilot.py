"""TRANSPORT-JEPA-02: learned Boolean reachability development pilot."""
import argparse, json, platform
from pathlib import Path
from fractions import Fraction
import torch
from torch import nn
import torch.nn.functional as F
N,D,T,CUT=8,8,4,2
ROOTS,CONT,STEPS,BATCH=64,8,800,64
SEEDS,ARMS=(11,23,37),('task','aligned','shuffled')
DEV,CAL=820001,830001
KEYS=('native','correct','wrong','independent','wrong_norm','independent_norm','zero')

def relation(g,b,t):
    p=torch.rand(b,t,N,N,generator=g).argsort(-1)
    return F.one_hot(p[...,0],N).float()+F.one_hot(p[...,1],N).float()*(torch.rand(b,t,N,1,generator=g)<.35)

def sample(g,b,t=T):
    return relation(g,b,t),F.one_hot(torch.randint(N,(b,),generator=g),N).float()

def qdraw(g,b):return torch.rand(b,N,generator=g).argsort(-1)
def gather(h,q):return h.gather(1,q[...,None].expand_as(h))
def transport(a,s,q):
    b,t,n,_=a.shape
    return a.gather(2,q[:,None,:,None].expand(b,t,n,n)).gather(3,q[:,None,None,:].expand(b,t,n,n)),s.gather(1,q)

def oracle(a,s):
    states=[]
    for edge in a.unbind(1):
        s=((s[:,None,:]@edge).squeeze(1)>0).float();states.append(s)
    return states

class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos=nn.Parameter(torch.randn(N,D)*.2)
        self.init=nn.Linear(1,D)
        self.mix=nn.Sequential(nn.Linear(N*D+N+D,96),nn.GELU(),nn.Linear(96,D))
        self.head=nn.Linear(D,1)
    def advance(self,h,a):
        states=[]
        for edge in a.unbind(1):
            # Learn interactions of flattened state with incoming edge tokens; no explicit routing.
            x=torch.cat((h.flatten(1)[:,None,:].expand(-1,N,-1),edge.transpose(1,2),self.pos.expand(h.shape[0],-1,-1)),dim=-1)
            h=torch.tanh(self.mix(x));states.append(h)
        return states
    def forward(self,a,s):return self.advance(self.init(s[...,None])+self.pos,a)
    def logits(self,states):return self.head(torch.stack(states,1)).squeeze(-1)

def train(seed,arm,steps):
    torch.manual_seed(seed)
    model,teacher=Mixer(),Mixer();teacher.load_state_dict(model.state_dict());teacher.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.003);g=torch.Generator().manual_seed(21000+seed)
    for _ in range(steps):
        a,s=sample(g,BATCH);q=qdraw(g,BATCH);ap,sp=transport(a,s,q)
        y,yp=map(lambda x:torch.stack(x,1),(oracle(a,s),oracle(ap,sp)))
        h,hp=model(a,s),model(ap,sp)
        with torch.no_grad():target=teacher(a,s)
        align=q.roll(1,1) if arm=='shuffled' else q
        aux=torch.stack([F.mse_loss(z,gather(t,align)) for z,t in zip(hp,target)]).mean()
        loss=.5*(F.binary_cross_entropy_with_logits(model.logits(h),y)+F.binary_cross_entropy_with_logits(model.logits(hp),yp))+(0 if arm=='task' else 1)*aux
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            for d,p in zip(teacher.parameters(),model.parameters()):d.lerp_(p,.02)
    return model.eval()

def problem(base):
    columns=[[] for _ in range(6)]
    for i in range(ROOTS):
        g=torch.Generator().manual_seed(base+i)
        a,s=sample(g,1,CUT);q=qdraw(g,1);suffix=relation(g,CONT,T-CUT);other,os=sample(g,1,CUT)
        for col,x in zip(columns,(a,s,q,suffix[None],other,os)):col.append(x)
    a,s,q,suffix,other,os=map(torch.cat,columns);ap,sp=transport(a,s,q);sf=suffix.flatten(0,1)
    rep=lambda x:x.repeat_interleave(CONT,0)
    donor=oracle(a,s)[-1];native=oracle(ap,sp)[-1];ind=oracle(other,os)[-1];truth=oracle(sf,rep(native))[-1]
    exact={}
    for key,z in [('native',native),('correct',donor.gather(1,q)),('wrong',donor.gather(1,q.roll(1,1))),('independent',ind.gather(1,q)),('zero',torch.zeros_like(native))]:
        exact[key]=(oracle(sf,rep(z))[-1]==truth).all(-1).int().reshape(ROOTS,CONT).tolist()
    return a,s,q,sf,other,os,ap,sp,truth,exact

@torch.no_grad()
def evaluate(model,base):
    a,s,q,sf,other,os,ap,sp,truth,exact=problem(base)
    orig,recv=model(a,s),model(ap,sp);donor,native=orig[-1],recv[-1]
    aligned,wrong,ind=gather(donor,q),gather(donor,q.roll(1,1)),gather(model(other,os)[-1],q)
    match=lambda z:z*(native.flatten(1).norm(dim=1)/z.flatten(1).norm(dim=1).clamp_min(1e-12))[:,None,None]
    out={};rep=lambda x:x.repeat_interleave(CONT,0)
    for key,z in zip(KEYS,(native,aligned,wrong,ind,match(wrong),match(ind),torch.zeros_like(native))):
        pred=model.logits(model.advance(rep(z),sf))[:,-1]>0
        out[key]=(pred==truth).all(-1).int().reshape(ROOTS,CONT).tolist()
        out[key+'_bits']=(pred==truth).float().mean(-1).reshape(ROOTS,CONT).tolist()
    var=native.var(1,unbiased=False).mean(-1)
    spectrum=torch.linalg.svdvals(native-native.mean(1,keepdim=True)).square();prob=spectrum/spectrum.sum(-1,keepdim=True).clamp_min(1e-12)
    rank=(-(prob*prob.clamp_min(1e-12).log()).sum(-1)).exp()
    out.update(mse=(native-aligned).square().mean((1,2)).tolist(),variance=var.tolist(),rank=rank.tolist(),norm=native.flatten(1).norm(dim=1).tolist(),depth_mse=torch.stack([(r-gather(d,q)).square().mean((1,2)) for d,r in zip(orig,recv)],1).tolist())
    return out

def checks():
    g=torch.Generator().manual_seed(7);a,s=sample(g,128);q=qdraw(g,128);ap,sp=transport(a,s,q)
    assert ((a.sum(-1)==1)|(a.sum(-1)==2)).all()
    assert (a.sum(-1)==2).any() and (a.sum(-2)>1).any()
    assert torch.equal(transport(ap,sp,q.argsort(1))[0],a)
    assert torch.equal(transport(ap,sp,q.argsort(1))[1],s)
    assert not (q==q.roll(1,1)).any()
    assert all(torch.equal(x.gather(1,q),y) for x,y in zip(oracle(a,s),oracle(ap,sp)))
    assert all(all(row) for base in (CAL,DEV) for row in problem(base)[-1]['correct'])

def avg(x):return float(torch.tensor(x,dtype=torch.float64).mean())
def summary(runs):
    result={}
    for arm in ARMS:
        rs=[r['scores'] for r in runs if r['arm']==arm]
        result[arm]={k:avg([r[k] for r in rs]) for k in (*KEYS,*(k+'_bits' for k in KEYS),'mse','variance','rank','norm')}
        result[arm]['depth_mse']=torch.tensor([r['depth_mse'] for r in rs],dtype=torch.float64).mean((0,1)).tolist()
        result[arm]['normalized_mse']=result[arm]['mse']/max(result[arm]['variance'],1e-12)
    def counts(arm,i,k):return sum(sum(r['scores'][k][i]) for r in runs if r['arm']==arm)
    den=len(SEEDS)*CONT
    primary=[counts('aligned',i,'correct')-counts('task',i,'correct') for i in range(ROOTS)]
    sham=[counts('shuffled',i,'correct')-counts('task',i,'correct') for i in range(ROOTS)]
    result.update(root_effects={'primary_numerators':primary,'sham_numerators':sham,'denominator':den},primary_delta=sum(primary)/(ROOTS*den),sham_delta=sum(sham)/(ROOTS*den),sham_max_abs=max(map(abs,sham))/den)
    for name,base in [('structural_ceiling',DEV),('calibration_ceiling',CAL)]:result[name]={k:avg(v) for k,v in problem(base)[-1].items()}
    result['task_headroom']=max(result['task']['native'],result['task']['correct'])<=.90
    result['task_above_zero']=result['task']['native']-result['task']['zero']>=.10
    result['variance_gate']=result['aligned']['variance']>=.05*result['task']['variance'] and result['aligned']['variance']>=1e-6
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--out',type=Path,default=Path('receipt.json'));p.add_argument('--checks-only',action='store_true');args=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);checks()
    if args.checks_only:print('7 assertion statements passed');return
    runs=[]
    for seed in SEEDS:
        for arm in ARMS:
            model=train(seed,arm,args.steps);runs.append({'seed':seed,'arm':arm,'scores':evaluate(model,DEV)});args.out.with_suffix('.partial.json').write_text(json.dumps(runs,sort_keys=True,separators=(',',':'))+'\n');print(seed,arm,flush=True)
    result=summary(runs)
    receipt={'experiment':'TRANSPORT-JEPA-02','evidence':'development_only','python':platform.python_version(),'torch':str(torch.__version__),'steps':args.steps,'seeds':SEEDS,'roots':ROOTS,'continuations':CONT,'dev_seed':DEV,'cal_seed':CAL,'parameters':sum(p.numel() for p in Mixer().parameters()),'summary':result,'runs':runs}
    args.out.write_text(json.dumps(receipt,sort_keys=True,separators=(',',':'))+'\n')
    e=result['root_effects'];den=e['denominator']
    spec={'schema_version':1,'experiment_id':'TRANSPORT-JEPA-02','independent_unit':'synthetic prefix root conditional on three fitted seeds','alpha':'0.05','scientific_min_effect':'0.10','target_effect':'0.15','measurement_resolution':str(Fraction(1,den)),'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':1,'confirm_units_planned':128,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':[{'unit_id':str(i),'paired_effect':str(Fraction(a,den)),'sham_effects':[str(Fraction(b,den))]} for i,(a,b) in enumerate(zip(e['primary_numerators'],e['sham_numerators']))]}
    args.out.with_suffix('.preflight.json').write_text(json.dumps(spec,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='root_effects'},indent=2))

if __name__=='__main__':main()
