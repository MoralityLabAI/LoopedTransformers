"""Score clean observation files against the local exact oracle."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from gym import ALPHABET, choice, digest, require, summarize, validate_oracle, validate_scores, write_json


def report(public,oracle,rows):
    validate_oracle(public,oracle)
    expected={c["case_id"]:c for r in oracle["roots"] for c in r["cases"].values()}
    seen={}
    provenance=None
    for row in rows:
        key=row["case_id"]
        require(key in expected and key not in seen,"unknown/duplicate case")
        require(row["public_sha256"]==digest(public),"manifest mismatch")
        require(key==row["root_id"]+"/"+row["role"],"root/role mismatch")
        ident=tuple(str(row[k]) for k in ("model_id","tokenizer_revision","source_sha256","visits"))
        require(provenance is None or provenance==ident,"mixed run identity")
        provenance=ident
        require(set(row["digit_ids"])==set(ALPHABET) and len(set(row["digit_ids"].values()))==10,
                "invalid contextual digit ids")
        validate_scores(row["native_logp"])
        greedy=row["native_greedy_token_id"]
        expected_digit=None if row["native_greedy_tied"] else next((d for d,t in row["digit_ids"].items() if t==greedy),None)
        require(expected_digit==row["native_greedy_digit"],"greedy digit mismatch")
        require([r["visit"] for r in row["readouts"]]==row["visits"],"visit coverage mismatch")
        for readout in row["readouts"]:
            for arm in ("logit","coda","blend"):
                validate_scores(readout[arm+"_logp"])
                tokens=readout[arm+"_top10"]
                require(len(tokens)==10 and len(set(tokens))==10,"top10 invalid")
        seen[key]=row
    roots=[]
    for root in oracle["roots"]:
        r={"root_id":root["root_id"],"family":root["family"],"cases":[]}
        for role,c in root["cases"].items():
            row=seen.get(c["case_id"])
            if row is None:continue
            target=c["intermediate"];tid=row["digit_ids"][target]
            result={"role":role,"native_final_correct":row["native_greedy_digit"]==c["final"],"visits":[]}
            for x in row["readouts"]:
                v={"visit":x["visit"]}
                for arm in ("logit","coda","blend"):
                    v[arm+"_forced_choice"]=choice(x[arm+"_logp"],target)
                    v[arm+"_top10"]=int(tid in x[arm+"_top10"])
                    v[arm+"_target_logp"]=x[arm+"_logp"][target]
                v["coda_vs_logit_nats"]=v["coda_target_logp"]-v["logit_target_logp"]
                result["visits"].append(v)
            r["cases"].append(result)
        roots.append(r)
    complete=[r for r in roots if len(r["cases"])==2]
    effects={}
    visits=sorted({v["visit"] for r in complete for c in r["cases"] for v in c["visits"]})
    for visit in visits:
        for arm in ("coda","blend"):
            for metric in ("forced_choice","top10"):
                ds=[]
                for r in complete:
                    vs=[next(v for v in c["visits"] if v["visit"]==visit) for c in r["cases"]]
                    ds.append(sum(v[arm+"_"+metric]-v["logit_"+metric] for v in vs)/2)
                effects[f"{visit}/{arm}_vs_logit/{metric}"]=summarize(ds)
    return {"scope":"exposed development observations only; alternate lenses, no intervention",
            "n_roots_expected":len(roots),"n_complete_roots":len(complete),
            "n_cases_expected":len(expected),"n_cases_captured":len(seen),
            "native_final_exact":sum(c["native_final_correct"] for r in roots for c in r["cases"]),
            "effects_complete_root_descriptive":effects,"root_records":roots,
            "confirmation_authorized":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public",type=Path,required=True);p.add_argument("--oracle",type=Path,required=True)
    p.add_argument("--captures",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[json.loads(f.read_text(encoding="utf-8")) for f in sorted(a.captures.glob("*.json"))]
    result=report(json.loads(a.public.read_text()),json.loads(a.oracle.read_text()),rows)
    write_json(a.out,result)


if __name__=="__main__":
    main()
