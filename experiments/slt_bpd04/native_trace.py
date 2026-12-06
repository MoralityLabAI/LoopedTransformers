"""Raw full base-rollout retention custody for the pinned free SLT route.

The provider returns token IDs. Preserve them exactly, including observed
special tokens. Never reconstruct a hidden reasoning trace from visible text.
No live calls in CI. Replay is hard-target imitation, not full-vocab KL.
"""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
from experiments.slt_bpd03.native import MODEL
from experiments.slt_bpd03.curriculum import digest,verified,lcd_source
from experiments.slt_bpd03.run import Journal,load_roots,native_session,model_seed

SCHEMA="slt-bpd04/base-rollout/v1"
def row_digest(r):
    return digest({k:v for k,v in r.items() if k!="sha256"})

def verify_row(r):
    if r["schema"]!=SCHEMA or r["model"]!=MODEL or r["source_checkpoint"] is not None or row_digest(r)!=r["sha256"]:raise ValueError("base rollout identity/digest")
    if r["split"] not in ("train","calibration"):raise ValueError("evaluation root cannot enter retention bank")
    p,c=r["prompt_ids"],r["completion_ids"]
    if not p or any(type(t)is not int or t<0 for t in [*p,*c]) or len(c)>r["cap"] or len(p)+r["cap"]>65536:raise ValueError("token geometry")
    if r["completion_tokens"]!=len(c) or r["prompt_tokens"]!=len(p):raise ValueError("token count mismatch")
    admitted=bool(r["verified"] and r["stop_reason"]=="stop" and len(c)>0 and len(c)<r["cap"])
    if r["admitted"]!=admitted:raise ValueError("termination/admission mismatch")
    return admitted
def replay_tokens(row):
    if not verify_row(row):raise ValueError("unverified or truncated rollout cannot be a target")
    p=row["prompt_ids"];c=row["completion_ids"]
    return [*p,*c],[0.]*len(p)+[1.]*len(c)

def capture(live,sampler,root,effort,cap,seed,lcd,lean):
    if root.split not in ("train","calibration"):raise ValueError("retention collection restricted to declared development train/calibration")
    model_input,_=live.prompt(root.prompt,effort)
    p=list(model_input.to_ints())
    if len(p)!=model_input.length or len(p)+cap>65536:raise ValueError("provider prompt contract")
    live.check()
    response=live.result(sampler.sample(prompt=model_input,num_samples=1,
        sampling_params=live.tinker.SamplingParams(max_tokens=cap,temperature=0,seed=seed,stop=live.renderers[effort].stop()))).sequences[0]
    c=list(response.tokens);raw=live.renderers[effort].tokenizer.decode(c)
    parts=raw.rsplit("<|content_text|>",1)
    answer=parts[-1].split("<|end_message|>",1)[0].strip() if len(parts)==2 else ""
    ok=bool(verified(root,answer,lcd,lean));stop=str(response.stop_reason)
    r={"schema":SCHEMA,"model":MODEL,"source_checkpoint":None,"root":root.id,"structure":root.structure,"family":root.family,"split":root.split,
       "prompt_sha256":hashlib.sha256(root.prompt.encode()).hexdigest(),"effort":effort,"seed":seed,"cap":cap,
       "prompt_ids":p,"completion_ids":c,"prompt_tokens":len(p),"completion_tokens":len(c),
       "stop_reason":stop,"visible_answer":answer,"verified":ok,"admitted":bool(ok and stop=="stop" and 0<len(c)<cap)}
    r["sha256"]=row_digest(r);verify_row(r);return r

def datum(live,row):
    tokens,weights=replay_tokens(row)
    return live.datum(tokens,weights)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--roots",type=Path,required=True);p.add_argument("--lcd",required=True);p.add_argument("--lean",required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--max-roots",type=int,default=16);p.add_argument("--cap",type=int,default=4096);a=p.parse_args()
    if not 1<=a.max_roots<=32 or not 1<=a.cap<=8192:raise ValueError("bounded free-only collection")
    roots,manifest=load_roots(a.roots);lcd=lcd_source(a.lcd)
    # Existing SLT03 roots are exposed. Use a NEW private generated bundle.
    chosen=sorted((r for r in roots if r.split in ("train","calibration")),key=lambda r:(r.split,r.family,r.id))[:a.max_roots]
    a.out.mkdir(parents=True,exist_ok=False);j=Journal(a.out/"events.jsonl")
    with native_session(j) as live:
        sampler=live.sampler()
        with (a.out/"rollouts.jsonl").open("x") as f:
            for root in chosen:
                for effort in (.2,.7):
                    r=capture(live,sampler,root,effort,a.cap,model_seed("slt04",root.id,effort),lcd,a.lean)
                    f.write(json.dumps(r,sort_keys=True,allow_nan=False)+"\n");f.flush()
                    j.emit("rollout_saved",root=root.id,effort=effort,admitted=r["admitted"],completion_tokens=r["completion_tokens"],sha256=r["sha256"])
if __name__=="__main__":main()
