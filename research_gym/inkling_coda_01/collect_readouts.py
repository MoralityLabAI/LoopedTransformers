"""Native NDIF clean readout collector, using the archived competition coda.

Development-only. Requires the authorized endpoint and the pinned starter env.
No submission, hidden labels, weight downloads, or intervention writes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from gym import ARCHIVE, ALPHABET, CORE_VISITS, digest, require, write_json

LENS_PATH = "LoopedLensChallenge/outputs/swl01/contest/coda-candidate/lenses.py"


def contextual_digit_ids(tokenizer, prompt):
    ids=tokenizer.encode(prompt,add_special_tokens=False)
    digits=[]
    for d in ALPHABET:
        full=tokenizer.encode(prompt+" "+d,add_special_tokens=False)
        require(full[:-1]==ids and len(full)==len(ids)+1,
                f"non-single-token contextual digit {d}")
        digits.append(full[-1])
    require(len(set(digits))==10,"digit token collision")
    return ids,digits


def collect(args):
    import torch
    import nnsight
    from nnsight import TransformersModel
    from transformers import AutoTokenizer

    pub=json.loads(args.public.read_text(encoding="utf-8"))
    require(pub["split"] in ("fit","dev","calibration"),"development only")
    require(args.limit>0 and args.limit<=64,"explicit root limit 1..64")
    # Use the exact original whole-sequence coda function; no implicit checkout.
    sha=subprocess.check_output(["git","-C",str(args.archive),"rev-parse","HEAD"],text=True).strip()
    require(sha==ARCHIVE,"archive checkout must be detached at the pinned commit")
    source=args.archive/LENS_PATH
    sys.path.insert(0,str(source.parent))
    import lenses
    require(Path(lenses.__file__).resolve()==source.resolve(),"incorrect lens module")
    nnsight.register(lenses)
    model=TransformersModel(args.model_id)
    tokenizer=AutoTokenizer.from_pretrained(args.model_id,revision=args.tokenizer_revision)
    cfg=model.config.text_config
    require((cfg.num_hidden_layers,cfg.loop_layer_index_start,cfg.loop_layer_index_end,
             cfg.loop_num_passes)==(24,6,18,3),"unexpected Inkling topology")
    visits=list(args.visits)
    require(visits==sorted(set(visits)) and all(v in CORE_VISITS for v in visits),"visit list")
    addresses=[lenses.visit_address(cfg,v) for v in visits]
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    for root in pub["roots"][:args.limit]:
        for role in ("recipient","donor"):
            case=root["cases"][role]
            path=args.out/(root["root_id"]+"-"+role+".json")
            if path.exists():
                prev=json.loads(path.read_text())
                require(prev["public_sha256"]==digest(pub) and prev["model_id"]==args.model_id
                        and prev["visits"]==visits and prev["source_sha256"]==source_hash
                        and prev["tokenizer_revision"]==args.tokenizer_revision,"resume provenance mismatch")
                continue
            ids,digit_ids=contextual_digit_ids(tokenizer,case["prompt"])
            input_ids=torch.tensor([ids])
            position=len(ids)-1
            # Mirror the official starter trace ordering. Return only fixed-digit
            # distributions and top-k IDs; all ten labels are treated identically.
            saved=[]
            with model.session(remote=True):
                with model.trace({"input_ids":input_ids,"attention_mask":torch.ones_like(input_ids)}) as tracer:
                    for layer,run in addresses:
                        for _ in tracer.iter[run]:
                            state=lenses.layers(model)[layer].input
                            raw=lenses.logit_lens(model,state[0,position]).float()
                            coda=lenses.coda_lens(model,state,position).float()
                            p=raw.log_softmax(-1)
                            q=coda.log_softmax(-1)
                            blend=torch.logaddexp(p,q)-0.6931471805599453
                            saved.append((p[digit_ids].cpu(),q[digit_ids].cpu(),
                                          blend[digit_ids].cpu(),
                                          p.topk(10).indices.cpu(),q.topk(10).indices.cpu(),
                                          blend.topk(10).indices.cpu()))
                    # This is research on fresh public synthetic prompts, not a
                    # challenge entry. Capture the true model output separately.
                    native=model.output.logits[0,position].float()
                    native_p=native.log_softmax(-1)
                    native_digit_lp=native_p[digit_ids].cpu()
                    native_best=native_p.topk(2)
                    final_ids=native_best.indices.cpu()
                    final_values=native_best.values.cpu()
                nnsight.save(saved)
                nnsight.save(native_digit_lp)
                nnsight.save(final_ids)
                nnsight.save(final_values)
            records=[]
            for visit,entry in zip(visits,saved):
                p,q,b,pt,qt,bt=entry
                records.append({"visit":visit,
                     "logit_logp":dict(zip(ALPHABET,p.tolist())),
                     "coda_logp":dict(zip(ALPHABET,q.tolist())),
                     "blend_logp":dict(zip(ALPHABET,b.tolist())),
                     "logit_top10":pt.tolist(),"coda_top10":qt.tolist(),"blend_top10":bt.tolist()})
            require(len(records)==len(visits),"incomplete trace")
            greedy=final_ids.tolist()[0]
            tied=final_values.tolist()[0]==final_values.tolist()[1]
            result={"scope":"native clean readout; unsoftcapped lens scores; actual native output",
                    "public_sha256":digest(pub),"root_id":root["root_id"],"case_id":case["case_id"],
                    "role":role,"model_id":args.model_id,"tokenizer_revision":args.tokenizer_revision,
                    "source_sha256":source_hash,"visits":visits,"input_ids_sha256":digest(ids),
                    "digit_ids":dict(zip(ALPHABET,digit_ids)),"readouts":records,
                    "native_logp":dict(zip(ALPHABET,native_digit_lp.tolist())),
                    "native_greedy_token_id":greedy,"native_greedy_tied":bool(tied),
                    "native_greedy_digit":None if tied or greedy not in digit_ids else ALPHABET[digit_ids.index(greedy)]}
            write_json(path,result)
            print("saved",path.name,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--public",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model-id",required=True)
    p.add_argument("--tokenizer-revision",required=True)
    p.add_argument("--limit",type=int,default=2)
    p.add_argument("--visits",type=int,nargs="+",default=list(CORE_VISITS))
    p.add_argument("--run",action="store_true")
    a=p.parse_args()
    require(a.run,"explicit --run required; no remote execution by default")
    collect(a)


if __name__=="__main__":
    main()
