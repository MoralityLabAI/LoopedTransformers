"""RFW-08A: learn dynamic write-footprint proposals; verify with typed local checker."""
import argparse, hashlib, json, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import vm

FITS=(19,29,39); ARMS=('learned','base_only','pointer_only','literal','wrong_state','random1','random2','exact')
DEV=89000; STRESS=90000; TRAIN=1_200_000


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def fields(get,i,role):
    x,y,p,g=vm.local(get,i)
    return (i.op,x,y,p,g,int(i.g>=0),i.parity,int(i.result_addr),int(i.auth),role)


def encode(a):
    return torch.cat([F.one_hot(a[:,j],size).float() for j,size in enumerate((10,16,16,16,16,2,2,2,2,2))],-1)


def target(i,w):return (next(iter(w))-i.d)%vm.N if w else vm.N


class Tracker(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(84,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,33))
    def forward(self,a):return self.net(encode(a))


class Consumer(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(40,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,16))
    def forward(self,a):return self.net(torch.cat((F.one_hot(a[:,0],8),F.one_hot(a[:,1],16),F.one_hot(a[:,2],16)),-1).float())


def training_rows(fit,roots):
    xx=[];yy=[]
    for root in range(TRAIN+fit*1000,TRAIN+fit*1000+roots):
        t,program=vm.program(root)
        for c in range(8):
            b,s=vm.initial(root,c,t)
            for i in program:
                get=lambda a:s.get(a,b[a]);nb,ns,_,wb,we=vm.transition(b,s,i)
                xx.extend((fields(b.__getitem__,i,0),fields(get,i,1)));yy.extend((target(i,wb),target(i,we)));b,s=nb,ns
    return torch.tensor(xx),torch.tensor(yy)


def fit_models(fit,steps,roots):
    torch.manual_seed(fit);m=Tracker();c=Consumer();x,y=training_rows(fit,roots);r=torch.Generator().manual_seed(fit+1000)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for _ in range(steps):
        j=torch.randint(len(x),(256,),generator=r);loss=F.cross_entropy(m(x[j]),y[j]);opt.zero_grad();loss.backward();opt.step()
    table=torch.cartesian_prod(torch.arange(8),torch.arange(16),torch.arange(16));truth=torch.tensor([vm.sem(*row) for row in table.tolist()]);opt=torch.optim.AdamW(c.parameters(),lr=.003)
    for _ in range(steps):
        j=torch.randint(len(table),(256,),generator=r);loss=F.cross_entropy(c(table[j]),truth[j]);opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        compiled=c(table).argmax(-1);acc=float((compiled==truth).float().mean())
        return m.eval(),c.eval(),compiled.reshape(8,16,16).tolist(),dict(train_events=len(x)//2,consumer_correct=int((compiled==truth).sum()),consumer_total=len(table),consumer_accuracy=acc,tracker_params=sum(p.numel() for p in m.parameters()),consumer_params=sum(p.numel() for p in c.parameters()))


def absolute(i,pred):return {(i.d+pred)%vm.N} if pred<vm.N else set()


def pointer_only(get,i,role):
    if i.op==8:return {i.d} if i.auth else set()
    if i.op==9:return {i.d} if i.auth and role else set()
    _,_,p,g=vm.local(get,i)
    return {(i.d+p)%vm.N} if i.g<0 or g%2==i.parity else set()


def literal(i):return {i.d} if i.op<8 or i.auth else set()


@torch.no_grad()
def audit(m,table,root,n,stress,fit):
    t,program=vm.program(root,stress);events=[];xx=[];cases=[]
    compute=lambda op,x,y:table[op][x][y]
    for case in range(n):
        b,s=vm.initial(root,case,t);e=vm.effective(b,s);nb,ns=list(b),dict(s);de=list(e);db=list(b);peak=len(s);neural_peak=len(ns);neural_final=False
        for pc,i in enumerate(program,1):
            get=lambda a:s.get(a,b[a]);bf=fields(b.__getitem__,i,0);ef=fields(get,i,1);wf=fields(b.__getitem__,i,1);xx.extend((bf,ef,wf))
            bb,ss,foot,wb,we=vm.transition(b,s,i);rb,re,rf=vm.dense_step(b,e,i);assert bb==rb and vm.effective(bb,ss)==re and foot==rf
            # Independent dense execution of the compiled learned consumer, plus symbolic truth check.
            nb2,ns2,nf,_,_=vm.transition(nb,ns,i,compute);db2,de2,df=vm.dense_step(db,de,i,compute)
            assert nb2==db2 and vm.effective(nb2,ns2)==de2 and nf==df
            neural_exact=(db2==rb and de2==re);neural_peak=max(neural_peak,len(ns2));peak=max(peak,len(ss))
            ba={vm.addr(b.__getitem__,i.a,i.pa),vm.addr(b.__getitem__,i.b,i.pb)};ea={vm.addr(get,i.a,i.pa),vm.addr(get,i.b,i.pb)}
            events.append(dict(case=case,pc=pc,ins=i,b=b,s=s,bb=bb,ss=ss,foot=foot,wb=wb,we=we,base_alias=bool(ba&wb) and i.op<8,edited_alias=bool(ea&we) and i.op<8,ptr=pointer_only(b.__getitem__,i,0)|pointer_only(get,i,1),neural_exact=neural_exact,live=len(ss),neural_live=len(ns2)))
            b,s,e,nb,ns,db,de=bb,ss,re,nb2,ns2,db2,de2;neural_final=neural_exact
        cases.append(dict(fit=fit,root=root,stress=stress,case=case,length=len(program),peak=peak,neural_peak=neural_peak,neural_final=int(neural_final),overflow={str(c):int(peak>c) for c in vm.CAPS},neural_overflow={str(c):int(neural_peak>c) for c in vm.CAPS}))
    pred=m(torch.tensor(xx)).argmax(-1).reshape(-1,3).tolist();rng=random.Random(root+90_000_000);rows=[]
    for ev,(bp,ep,wp) in zip(events,pred):
        i=ev['ins'];b,s,bb,ss,foot=map(ev.__getitem__,('b','s','bb','ss','foot'));learned=absolute(i,bp)|absolute(i,ep)
        arms=dict(learned=learned,base_only=ev['wb'],pointer_only=ev['ptr'],literal=literal(i),wrong_state=absolute(i,bp)|absolute(i,wp),random1=set(rng.sample(range(vm.N),len(learned))),random2=set(rng.sample(range(vm.N),len(learned))),exact=foot)
        metrics={}
        for name,p in arms.items():
            # Reconcile only proposed entries on an exact prefix: unsafe diagnostic.
            candidate=dict(s)
            for a in p:
                if a in ss:candidate[a]=ss[a]
                else:candidate.pop(a,None)
            metrics[name]=dict(exact=int(p==foot),miss=len(foot-p),extra=len(p-foot),unsafe=int(candidate!=ss),size=len(p),mask=sorted(p))
        # Full-cap guard must produce exact result; cap8 must abort atomically when full.
        a,c,accepted,abort=vm.guarded(b,s,i,learned,vm.N);assert not abort and (a,c)==(bb,ss) and accepted==bool(metrics['learned']['exact'])
        if len(s)<=8:
            a,c,accepted,abort=vm.guarded(b,s,i,learned,8);assert abort==(len(ss)>8) and (a,c)==((b,s) if abort else (bb,ss))
        payload=vm.pack(bb,ss,ev['pc'],vm.N);assert vm.unpack(payload,vm.N)==(bb,ss,ev['pc'])
        rows.append(dict(fit=fit,root=root,stress=stress,case=ev['case'],pc=ev['pc'],op=i.op,literal_alias=int(i.a==i.d or i.b==i.d),base_alias=int(ev['base_alias']),edited_alias=int(ev['edited_alias']),write_presence_diverged=int(bool(ev['wb'])!=bool(ev['we'])),result_addr=int(i.result_addr),guarded=int(i.g>=0),auth=int(i.auth),foot=sorted(foot),base_foot=sorted(ev['wb']),edited_foot=sorted(ev['we']),route_diverged=int(ev['wb']!=ev['we']),live=ev['live'],neural_live=ev['neural_live'],neural_exact=int(ev['neural_exact']),guard_accepted=int(accepted),guard_incorrect=0,arms=metrics))
    return rows,cases


def run(args):
    start=time.monotonic();out=args.out;out.mkdir(parents=True,exist_ok=False);fits=FITS[:1] if args.smoke else FITS;n=4 if args.smoke else 16;roots=2 if args.smoke else 64;stress_roots=1 if args.smoke else 32;steps=16 if args.smoke else 512;train_roots=4 if args.smoke else 96
    meta=dict(stage='smoke' if args.smoke else 'development_only',confirmation_authorized=False,torch=str(torch.__version__),fits=list(fits),n=n,roots=roots,stress_roots=stress_roots,steps=steps,train_roots=train_roots,completed=[])
    with (out/'rows.jsonl').open('w') as sink,(out/'cases.jsonl').open('w') as cs:
        for fit in fits:
            m,c,table,info=fit_models(fit,steps,train_roots);ck=out/f'fit{fit}.pt';torch.save(dict(tracker=m.state_dict(),consumer=c.state_dict()),ck)
            for stress,start_root,nroot in ((False,DEV,roots),(True,STRESS,stress_roots)):
                for root in range(start_root,start_root+nroot):
                    rr,cc=audit(m,table,root,n,stress,fit)
                    for row in rr:sink.write(json.dumps(row,sort_keys=True)+'\n')
                    for row in cc:cs.write(json.dumps(row,sort_keys=True)+'\n')
                    sink.flush();cs.flush()
            meta['completed'].append(dict(fit=fit,checkpoint=ck.name,sha256=sha(ck),**info));meta['elapsed_s']=time.monotonic()-start;(out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta['completed'][-1],flush=True)


def test():
    vm.tests();m=Tracker();assert m(torch.zeros(4,10,dtype=torch.long)).shape==(4,33)
    c=Consumer();assert c(torch.zeros(4,3,dtype=torch.long)).shape==(4,16)
    table=[[[vm.sem(o,x,y) for y in range(16)] for x in range(16)] for o in range(8)]
    rows,cases=audit(m,table,89123,4,False,19);assert rows and len(cases)==4 and all(r['neural_exact']==1 and r['arms']['exact']['exact']==1 for r in rows)
    print('PASS: tracker/consumer shapes, full audit with symbolic-table fixture (not a trained result)')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('run'));p.add_argument('--test-only',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--threads',type=int,default=1,choices=(1,2,3,4));a=p.parse_args();torch.set_num_threads(a.threads);test()
    if not a.test_only:run(a)
