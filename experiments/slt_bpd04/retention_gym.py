"""Constructed autoregressive reasoning/termination stress fixture.

The engineered teacher executes a permutation only when it consumes a WORK
(or compact continuation) instruction. Its native greedy outputs are tested.
A tied trainable residual adapter sees the emitted prefix, never oracle labels.
This is an objective engineering test, not empirical evidence about Inkling.
"""
from __future__ import annotations
import argparse,hashlib,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .objective import weighted_ce,credit_loss,retention_kl,grads,combine,mix_credit,norm,dot,probe_updates
from ._evalmath_preflight import preflight

K=8;WORK,S1,S2,ANS,EOS,BOS=range(K,K+6);V=K+6
RANK=4;STEPS=24;BATCH=32;RADIUS=.25;BETA=2.;GAMMA=.3
SEEDS=(4131,4132)
ARMS=("compact_uniform","compact_causal","compact_shuffled","kl_uniform","guard_uniform","guard_causal","guard_shuffled")
PRIMARY=("guard_causal","guard_shuffled")
def dump(p,v):Path(p).write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n")
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def roster(seed,n,lo,hi,used):
    rng=random.Random(seed);out=[]
    while len(out)<n:
        p=list(range(K));rng.shuffle(p);key=tuple(p)
        if key in used:continue
        used.add(key);depth=rng.randint(lo,hi);rid=hashlib.sha256(bytes(p)).hexdigest()
        out.append({"root_id":rid,"permutation":p,"depth":depth})
    return out
def batch(roots):
    P=[];Z=[];D=[];full=[];compact=[];answers=[];rid=[]
    for i,r in enumerate(roots):
        p=r["permutation"];d=r["depth"]
        if sorted(p)!=list(range(K)) or d<3:raise ValueError("invalid permutation root")
        inv=[p.index(j) for j in range(K)]
        for z in range(K):
            y=z;trace=[]
            for _ in range(d):y=p[y];trace.append(y)
            w=y
            for j in reversed(range(d)):
                w=inv[w]
                if w!=(trace[j-1] if j else z):raise ValueError("inverse oracle failed")
            P.append(p);Z.append(z);D.append(d);answers.append(y);rid.append(i)
            full.append([v for t in trace for v in (WORK,t)]+[ANS,y,EOS])
            compact.append([S1,trace[-3],S2,trace[-2],ANS,y,EOS])
    size=max(map(len,full));Y=torch.full((len(full),size),EOS,dtype=torch.long);M=torch.zeros_like(Y,dtype=torch.bool)
    for i,row in enumerate(full):Y[i,:len(row)]=torch.tensor(row);M[i,:len(row)]=True
    return {"p":torch.tensor(P),"z":torch.tensor(Z),"depth":torch.tensor(D),"full":Y,"mask":M,
        "compact":torch.tensor(compact),"answer":torch.tensor(answers),"root":torch.tensor(rid),"roots":roots}
def take(b,idx):
    return {k:v[idx] for k,v in b.items() if torch.is_tensor(v)}
class Adapter(nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        # Current semantic register, emitted token, phase, depth/work,
        # full public transition table and initial register.
        width=K+V+4+2+K*K+K
        self.left=nn.Parameter(torch.randn(width,RANK)*.12)
        self.right=nn.Parameter(torch.zeros(RANK,K+V))
    def forward(self,f):return (f@self.left)@self.right

def one(x,n):return F.one_hot(x,n).float()
def start(b):
    n=len(b["z"]);return one(b["z"],K),torch.zeros(n,dtype=torch.long),torch.zeros(n,dtype=torch.long)
def tick(b,state,previous,ad=None):
    h,count,phase=state
    p=b["p"];inv=p.argsort(-1)
    # Reading an observed state token replaces the register. The next
    # compact marker advances it, so the late forced state has causal
    # relevance conditional on the other report being clamped.
    value=previous<K;h=torch.where(value[:,None],one(previous.clamp_max(K-1),K),h)
    advance=(previous==WORK)|(previous==S2)|((previous==ANS)&(phase==2))
    h=torch.where(advance[:,None],h.gather(1,inv),h)
    count=count+(previous==WORK).long()
    phase=torch.where(previous==S1,1,phase);phase=torch.where(previous==S2,2,phase);phase=torch.where(previous==ANS,3,phase)
    f=torch.cat((h,one(previous,V),one(phase,4),count[:,None].float()/b["depth"][:,None],
        b["depth"][:,None].float()/12,one(p,K).reshape(len(h),-1),one(b["z"],K)),1)
    delta=torch.zeros(len(h),K+V) if ad is None else ad(f)
    h=h+.20*delta[:,:K]
    default=torch.where(count<b["depth"],WORK,ANS)
    target=torch.where(phase==1,S2,torch.where(phase==2,ANS,torch.where(phase==3,EOS,default)))
    marks=-2.+4.*one(target,V)
    emits=(previous==WORK)|(previous==S1)|(previous==S2)|(previous==ANS)
    vals=torch.cat((-2.+4.*h,torch.full((len(h),V-K),-2.)),1)
    logits=torch.where(emits[:,None],vals,marks)+delta[:,K:]
    return (h,count,phase),logits
def force(b,y,ad=None):
    state=start(b);prev=torch.full_like(b["z"],BOS);log=[]
    for t in range(y.shape[1]):
        state,q=tick(b,state,prev,ad);log.append(q);prev=y[:,t]
    return torch.stack(log,1)
def greedy(b,ad=None):
    state=start(b);prev=torch.full_like(b["z"],BOS);finished=torch.zeros_like(prev,dtype=torch.bool);all_tokens=[]
    cap=2*int(b["depth"].max())+6
    with torch.no_grad():
        for _ in range(cap):
            state,z=tick(b,state,prev,ad);prev=z.argmax(-1);prev=torch.where(finished,EOS,prev)
            all_tokens.append(prev);finished|=prev==EOS
            if bool(finished.all()):break
    return torch.stack(all_tokens,1).tolist()
def score(b,ad=None):
    seq=greedy(b,ad);rows=[]
    for i,ys in enumerate(seq):
        stop=EOS in ys;ys=ys[:ys.index(EOS)+1] if stop else ys
        marker=[j for j,t in enumerate(ys) if t==ANS]
        parsed=stop and len(marker)==1 and marker[0]==len(ys)-3 and 0<=ys[-2]<K
        ok=bool(parsed and ys[-2]==int(b["answer"][i]))
        rows.append({"root_id":b["roots"][int(b["root"][i])]["root_id"],"start":int(b["z"][i]),"target":int(b["answer"][i]),
          "tokens":ys,"stop":stop,"parsed":parsed,"correct":ok,"work_steps":ys.count(WORK),"completion_tokens":len(ys),
          "short_wrong":bool(stop and not ok and len(ys)<int(b["mask"][i].sum()))})
    rs={r["root_id"]:[] for r in b["roots"]}
    for x in rows:rs[x["root_id"]].append(float(x["correct"]))
    roots={k:sum(v)/len(v) for k,v in rs.items()}
    return {"accuracy":sum(roots.values())/len(roots),"root_scores":roots,"n":len(rows),"correct":sum(x["correct"] for x in rows),
        "parsed":sum(x["parsed"] for x in rows),"stopped":sum(x["stop"] for x in rows),"short_wrong":sum(x["short_wrong"] for x in rows),
        "mean_tokens":float(np.mean([x["completion_tokens"] for x in rows])),"mean_work":float(np.mean([x["work_steps"] for x in rows])),"rows":rows}
def credit(b):
    """Controlled forced-prefix credit with OTHER state report held fixed."""
    y=b["compact"];base=force(b,y)[:,5].argmax(-1);correct=base==b["answer"]
    if not bool(correct.all()):raise ValueError("constructed clean prefix not competent")
    out=[]
    for pos in (1,3):
        bad=y.clone();bad[:,pos]=(bad[:,pos]+1)%K
        wrong=force(b,bad)[:,5].argmax(-1)==b["answer"]
        out.append(correct.float()-wrong.float())
    d=((out[0]-out[1])/2).clamp(-.5,.5).detach()
    return d,{"stage_effects":[float(v.mean()) for v in out],"d_mean":float(d.mean()),"scope":"actual forced-prefix continuation in constructed teacher; other report clamped"}
def distribution(ad,b,reference):
    z=force(b,b["full"],ad);mean,roots=retention_kl(z,reference,b["mask"],root_index=b["root"])
    return mean,roots,z
def guard_metrics(ad,b,ref):
    mean,roots,z=distribution(ad,b,ref)
    before_eos=b["mask"]&(b["full"]!=EOS)
    drift=((z.softmax(-1)[...,EOS]-ref.softmax(-1)[...,EOS]).clamp_min(0)*before_eos).sum()/before_eos.sum()
    sc=score(b,ad)
    return {"mean_kl":max(0.,float(mean)),"worst_root_kl":max(0.,float(roots.max())),"mean_early_eos_excess":float(drift),
        "free_accuracy":sc["accuracy"],"mean_tokens":sc["mean_tokens"],"short_wrong":sc["short_wrong"]}
def admit(v):
    return v["mean_kl"]<=.08 and v["worst_root_kl"]<=.15 and v["mean_early_eos_excess"]<=.02 and v["free_accuracy"]>=.95

def fit(train,ret,cal,arm,seed,d,ret_ref,cal_ref):
    ad=Adapter(seed);params=tuple(ad.parameters());rng=torch.Generator().manual_seed(seed+900)
    history=[];used_calls=0
    for step in range(STEPS):
        i=torch.randint(len(train["z"]),(BATCH,),generator=rng);j=torch.randint(len(ret["z"]),(BATCH,),generator=rng)
        b=take(train,i);rb=take(ret,j);z=force(b,b["compact"],ad);mask=torch.ones_like(b["compact"],dtype=torch.bool)
        task=weighted_ce(z,b["compact"],mask)
        C=credit_loss(z,b["compact"],mask,torch.tensor([[1,3]]).expand(BATCH,2),d[i])
        gt=grads(task,params,retain_graph=True);gc=grads(C,params)
        rz=force(rb,rb["full"],ad);kl,_=retention_kl(rz,ret_ref[j],rb["mask"]);gr=grads(kl,params)
        sign=1 if arm.endswith("causal") else -1 if arm.endswith("shuffled") else 0
        anchor=gt if arm.startswith("compact") else combine(gt,gr,BETA)
        if arm.startswith("guard"):
            g,mix=mix_credit(anchor,gc,sign=sign,gamma=GAMMA)
        else:
            g=combine(anchor,gc,sign)
            mix={"anchor_norm":norm(anchor),"credit_norm":norm(gc),"dot":dot(anchor,gc),
                "coefficient":sign,"achieved_ratio":norm(gc)*abs(sign)/max(norm(anchor),1e-30),"status":"unscaled"}
        # Every arm measures all three candidate trials on the same separate
        # calibration bank. Unguarded arms deliberately accept the full step.
        rec=probe_updates(params,g,RADIUS,lambda:guard_metrics(ad,cal,cal_ref),
            admit if arm.startswith("guard") else lambda _:True,commit=True)
        history.append({"step":step+1,"task_loss":float(task.detach()),"kl":float(kl.detach()),"task_norm":norm(gt),
            "retention_norm":norm(gr),"credit":mix,"update":rec})
        used_calls+=len(rec["trials"])
    return ad,{"steps":STEPS,"trainable_parameters":sum(p.numel() for p in params),"history":history,"candidate_trials":used_calls,
        "accepted_updates":sum(x["update"]["status"]=="committed" for x in history),
        "actual_total_update_norm":sum(x["update"]["delivered_norm"] for x in history)}
def run(out):
    torch.set_num_threads(1);out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    used=set();tr=roster(55101,24,4,7,used);rr=roster(55102,16,4,7,used);cr=roster(55103,8,4,7,used)
    reg={"schema":"SLT-BPD04-stress/v1","scope":"constructed autoregressive objective stress fixture, not a pretrained language model",
      "arms":list(ARMS),"seeds":list(SEEDS),"steps":STEPS,"batch":BATCH,"radius":RADIUS,"rank":RANK,"beta":BETA,"gamma":GAMMA,
      "guard":{"mean_kl":.08,"worst_root_kl":.15,"early_eos_excess":.02,"free_accuracy_floor":.95},
      "primary":{"arm":PRIMARY[0],"control":PRIMARY[1],"population":"development","minimum":.05},
      "train":tr,"retention_train":rr,"calibration":cr,"evaluation_spec":{"development":[55104,24,4,7],"retention":[55105,24,4,7],"long":[55106,24,8,11]}}
    dump(out/"registration.json",reg)
    train,ret,cal=map(batch,(tr,rr,cr))
    d,cs=credit(train)
    with torch.no_grad():ref=force(ret,ret["full"]);cref=force(cal,cal["full"])
    for b in (train,ret,cal):
        if score(b)["accuracy"]!=1.:raise ValueError("base qualification failed")
    models={};fits={}
    for seed in SEEDS:
        folder=out/str(seed);folder.mkdir();models[str(seed)]={};fits[str(seed)]={}
        for arm in ARMS:
            ad,r=fit(train,ret,cal,arm,seed,d,ref,cref)
            p=folder/(arm+".pt");torch.save(ad.state_dict(),p);r["sha256"]=sha(p)
            fits[str(seed)][arm]=r;models[str(seed)][arm]=ad
    dump(out/"freeze.json",fits)
    ev={name:roster(*spec,used) for name,spec in reg["evaluation_spec"].items()};dump(out/"evaluation.json",ev)
    results={}
    for pop,roots in ev.items():
        b=batch(roots);res={"base":score(b),"seeds":{}}
        for sk,arms in models.items():res["seeds"][sk]={arm:score(b,ad) for arm,ad in arms.items()}
        results[pop]=res
    avg={}
    for pop,s in results.items():
        avg[pop]={"base":{k:v for k,v in s["base"].items() if k not in ("rows","root_scores")}}
        for arm in ARMS:
            ss=[s["seeds"][str(seed)][arm] for seed in SEEDS]
            avg[pop][arm]={k:float(np.mean([r[k] for r in ss])) for k in ("accuracy","mean_tokens","mean_work","short_wrong","parsed","stopped")}
    r=results["development"]["seeds"];root_ids=sorted(r[str(SEEDS[0])][PRIMARY[0]]["root_scores"])
    def diff(a,b,k):return float(np.mean([r[str(s)][a]["root_scores"][k]-r[str(s)][b]["root_scores"][k] for s in SEEDS]))
    effects=[diff(*PRIMARY,k) for k in root_ids]
    sham=[diff("guard_shuffled","guard_uniform",k) for k in root_ids]
    spec={"schema_version":1,"experiment_id":"SLT-BPD04-constructed-retention-pilot","independent_unit":"permutation root; starting states and seeds nested; shared grammar",
        "alpha":".05","scientific_min_effect":".05","target_effect":".10","measurement_resolution":".000001","sham_quantile":".95","sham_confidence":".95",
        "planned_comparisons":21,"confirm_units_planned":64,"pilot_from_development_only":True,"heldout_sealed":False,"units_independent":False,
        "pilot":[{"unit_id":k,"paired_effect":str(e),"sham_effects":[str(s)]} for k,e,s in zip(root_ids,effects,sham)]}
    report={"schema":"SLT-BPD04-results/v1","scope":reg["scope"],"registration_sha256":sha(out/"registration.json"),"freeze_sha256":sha(out/"freeze.json"),
        "evaluation_sha256":sha(out/"evaluation.json"),"credit":cs,"results":results,"averages":avg,
        "training":{"fits":len(SEEDS)*len(ARMS),"attempted_steps":len(SEEDS)*len(ARMS)*STEPS,
            "parameters":sorted({f["trainable_parameters"] for arms in fits.values() for f in arms.values()}),
            "candidate_trials":sum(f["candidate_trials"] for arms in fits.values() for f in arms.values()),
            "by_arm":{arm:{"accepted":sum(fits[str(s)][arm]["accepted_updates"] for s in SEEDS),
            "mean_initial_credit_ratio":float(np.mean([fits[str(s)][arm]["history"][0]["credit"]["achieved_ratio"] for s in SEEDS])),
            "mean_total_update_norm":float(np.mean([fits[str(s)][arm]["actual_total_update_norm"] for s in SEEDS]))} for arm in ARMS}},
        "primary_difference":float(np.mean(effects)),"primary_signs":[sum(e>0 for e in effects),sum(e<0 for e in effects),sum(e==0 for e in effects)],
        "preflight":preflight(spec),"preflight_input":spec,"wall_seconds":time.perf_counter()-started,"scientific_winner":None}
    dump(out/"summary.json",report)
    print("SLT04_FIXTURE "+json.dumps({k:v for k,v in report.items() if k not in ("results","preflight_input")},sort_keys=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
