"""INK-CODA-01: development-only exact targets, retrospective audit, native receipt scoring.

No dependencies or network access. No model forward, hidden labels, or confirmation
execution. Model collection is deliberately separated from oracle scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

ARCHIVE = "18b225b28ee2f058ab0984e5384680b34538f0c7"
EVALMATH = "814bc8f4bdac895f13c2811a204ba711503b8516"
VISITS = (12, 17, 24, 29, 36, 41, 42, 44, 46, 47)
CORE_VISITS = (17, 29, 41)
ARMS = ("clean", "zero", "donor", "random_a", "random_b", "zero_component", "candidate")
ALPHABET = tuple(str(i) for i in range(10))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    require(not p.exists(), f"refuse overwrite: {p}")
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def evaluate_task(family, structure, start):
    x = start
    trace = []
    if family == "mod10":
        for k in structure:
            x = (x + k) % 10
            trace.append(x)
    elif family == "permutation":
        for mapping in structure:
            require(sorted(mapping) == list(range(10)), "not a permutation")
            x = mapping[x]
            trace.append(x)
    else:
        raise ValueError("unknown family")
    require(len(trace) == 4, "expected four steps")
    return {"intermediate": str(trace[1]), "final": str(trace[3]), "trace": trace}


def generate(seed, count, split):
    """Fresh public synthetic roots; within-root recipient/donor share all operators.

    Only development roles are allowed. A fresh confirmation generator and release
    are separate work. Distinct seeds do not prove disjointness: compare structure
    fingerprints across all generated manifests before fitting.
    """
    require(split in ("fit", "dev", "calibration"), "confirmation is sealed")
    require(type(count) is int and 0 < count <= 10000, "count out of range")
    rng = random.Random(seed)
    roots, seen = [], set()
    while len(roots) < count:
        family = "mod10" if len(roots) % 2 == 0 else "permutation"
        if family == "mod10":
            structure = [rng.randrange(1, 10) for _ in range(4)]
        else:
            structure = [rng.sample(range(10), 10) for _ in range(4)]
        root_id = digest([family, structure])
        if root_id in seen:
            continue
        seen.add(root_id)
        a, b = rng.sample(range(10), 2)
        cases = {}
        for role, start in (("recipient", a), ("donor", b)):
            answers = evaluate_task(family, structure, start)
            if family == "mod10":
                operations = "\n".join(f"Step {i+1}: add {k}, keeping only the units digit." for i,k in enumerate(structure))
            else:
                operations = "\n".join(f"Step {i+1}: replace the current digit using mapping " +
                    ", ".join(f"{j}->{v}" for j,v in enumerate(mapping)) + "."
                    for i,mapping in enumerate(structure))
            prompt = (f"Start with digit {start}. Follow these four steps in order.\n{operations}\n"
                      "Keep the intermediate result after step 2 in mind; do not write it. "
                      "After step 4, give only the final digit.\nFinal digit:")
            cases[role] = {"case_id": root_id + "/" + role, "prompt": prompt,
                           "start": start, **answers}
        require(cases["recipient"]["intermediate"] != cases["donor"]["intermediate"], "ambiguous intermediate")
        require(cases["recipient"]["final"] != cases["donor"]["final"], "ambiguous final")
        roots.append({"root_id": root_id, "family": family, "structure": structure, "cases": cases})
    public = {"schema_version": 1, "split": split, "seed": seed,
              "roots": [{"root_id": r["root_id"], "family": r["family"],
                         "cases": {role: {"case_id": c["case_id"], "prompt": c["prompt"]}
                                   for role,c in r["cases"].items()}} for r in roots]}
    oracle = {"schema_version": 1, "split": split, "public_sha256": digest(public), "roots": roots}
    return public, oracle


def validate_oracle(public, oracle):
    require(oracle["public_sha256"] == digest(public), "public manifest mismatch")
    require(public["split"] == oracle["split"] and public["split"] in ("fit","dev","calibration"),
            "development-only manifest")
    require(len(public["roots"]) == len(oracle["roots"]) > 0, "root count mismatch")
    seen = set()
    for p, r in zip(public["roots"], oracle["roots"]):
        rid = r["root_id"]
        require(rid == p["root_id"] == digest([r["family"], r["structure"]]) and rid not in seen,
                "invalid or duplicate root")
        seen.add(rid)
        require(r["family"] == p["family"], "family mismatch")
        for role in ("recipient","donor"):
            a, b = p["cases"][role], r["cases"][role]
            require(a["case_id"] == b["case_id"] == rid+"/"+role and a["prompt"] == b["prompt"],
                    "case provenance mismatch")
            require(all(b[k] == v for k,v in evaluate_task(r["family"],r["structure"],b["start"]).items()),
                    "oracle mismatch")
        for k in ("intermediate","final"):
            require(r["cases"]["recipient"][k] != r["cases"]["donor"][k], "ambiguous pair")


def audit_archive(rows):
    """Original 72-root public-development comparison; no physical sham inferred."""
    names = ("reference","hybrid","ablation")
    counts = defaultdict(lambda: {k:0 for k in ("n", *names)})
    seen = set()
    values = []
    for row in rows:
        rid = row["id"]
        require(isinstance(rid,str) and rid and rid not in seen, "duplicate/missing archived id")
        seen.add(rid)
        status = row["statuses"]
        require(all(status.get(k) in ("pass","fail") for k in names), "unknown status")
        a = tuple(int(status[k]=="pass") for k in names)
        differences = {"hybrid_vs_ablation":a[1]-a[2],
                       "ablation_vs_reference":a[2]-a[0],"hybrid_vs_reference":a[1]-a[0]}
        require(row["differences"] == differences, "stored pair mismatch")
        v = counts[row["family"]]
        v["n"] += 1
        for k,x in zip(names,a):
            v[k] += x
        values.append(a)
    require(values, "empty archive")
    def pair(i,j):
        d = [a[i]-a[j] for a in values]
        return {"wins":d.count(1),"losses":d.count(-1),"ties":d.count(0),"effect":sum(d)/len(d)}
    return {"scope":"exposed retrospective only; archived local string judge",
            "n_rows":len(values), "unique_ids":len(seen),
            "counts":{k:sum(v[i] for v in values) for i,k in enumerate(names)},
            "families":dict(counts),"hybrid_vs_coda":pair(1,0),
            "zero_component_vs_coda":pair(2,0),"hybrid_vs_zero_component":pair(1,2),
            "verdict":"NO_INCREMENTAL_GAIN_IN_ARCHIVE" if all(a[1]==a[2] for a in values)
                      else "REVIEW_ARCHIVED_EFFECT",
            "causal_sham_calibrated":False,"confirmation_authorized":False}


def validate_scores(s):
    require(isinstance(s,dict) and set(s)==set(ALPHABET), "need all ten digit log probabilities")
    require(all(type(x) in (float,int) and math.isfinite(x) and x <= 1e-6 for x in s.values()),
            "bad log probability")
    require(sum(math.exp(x) for x in s.values()) <= 1.00001, "probability mass exceeds one")
    return s


def choice(scores, target):
    # A tie is failure; forced digit choice is explicitly not open-vocabulary generation.
    return int(all(scores[target] > v for k,v in scores.items() if k != target))


def summarize(values, seed=20261212, reps=2000):
    require(values, "empty contrast")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n))/n for _ in range(reps))
    return {"n_roots":n,"mean":sum(values)/n,
            "descriptive_bootstrap_95":[means[int(.025*reps)],means[min(reps-1,int(.975*reps))]],
            "positive":sum(x>0 for x in values),"negative":sum(x<0 for x in values),
            "zero":sum(x==0 for x in values)}


def score(public, oracle, rows, visit=41, dose=1.0):
    """One registered candidate and one visit; no search or held-out access.

    Each root has a complete seven-arm panel, one row per arm. Missing, failed,
    or physically inadmissible panels remain in the ITT denominator as zero
    candidate advantage (a coverage-penalized descriptive estimand, not a population causal effect) and block causal interpretation. Report qualified subset
    separately. Numeric readouts are normalized log probabilities over the full
    vocabulary (ten fixed digit masses returned). Native actual final logits use
    actual model output, including soft cap. Lens raw scores are a separate lane.
    """
    validate_oracle(public,oracle)
    require(visit in CORE_VISITS and math.isfinite(dose) and dose>0,"unregistered visit or dose")
    ids = {r["root_id"] for r in oracle["roots"]}
    panels = defaultdict(dict)
    for row in rows:
        rid, arm = row["root_id"],row["arm"]
        require(rid in ids and arm in ARMS and arm not in panels[rid], "unexpected or duplicate panel row")
        require(row["visit"]==visit and row["public_sha256"]==oracle["public_sha256"],"wrong source or visit")
        require(row["case_id"]==rid+("/donor" if arm=="donor" else "/recipient"),"wrong case/arm")
        require(row["status"] in ("ok","failed"),"invalid row status")
        if row["status"]=="ok":
            for field in ("latent_logp","coda_logp","native_logp"):
                validate_scores(row[field])
            require(row["native_greedy_digit"] is None or row["native_greedy_digit"] in ALPHABET,
                    "native full-vocabulary greedy digit or null required")
            for f in ("delivered_l2","prewrite_max_abs","clean_sham_max_abs"):
                require(type(row[f]) in (float,int) and math.isfinite(row[f]) and row[f]>=0,
                        "bad physical audit field")
            for f in ("model_id","runtime_id","tokenizer_sha256","candidate_sha256","recipient_ids_sha256"):
                require(isinstance(row[f],str) and row[f],f"missing {f}")
        panels[rid][arm]=row
    root_records=[]
    qualified=[]
    for root in oracle["roots"]:
        rid=root["root_id"]; p=panels[rid]
        rec={"root_id":rid,"family":root["family"],"eligible":False,
             "native_candidate_vs_zero_itt":0,"reason":"missing_or_failed_panel"}
        if set(p)!=set(ARMS) or any(r["status"]!="ok" for r in p.values()):
            root_records.append(rec);continue
        d=root["cases"]["donor"]; a=root["cases"]["recipient"]
        it,ft=d["intermediate"],d["final"]
        clean,zero,donor,ra,rb,base,cand=(p[k] for k in ARMS)
        fixed=("model_id","runtime_id","tokenizer_sha256","candidate_sha256","recipient_ids_sha256")
        same=all(len({r[k] for r in p.values()})==1 for k in fixed)
        # Donor row is unedited donor prompt positive reference; other arms are
        # recipient lanes. zero_component is the candidate's edit-free decoder.
        parity=(same and zero["prewrite_max_abs"]==0 and zero["delivered_l2"]==0
                and zero["clean_sham_max_abs"]<=1e-6 and clean["native_logp"]==zero["native_logp"]
                and clean["native_logp"]==base["native_logp"]
                and clean["native_greedy_digit"]==zero["native_greedy_digit"]==base["native_greedy_digit"]
                and all(p[k]["prewrite_max_abs"]==0 for k in ("random_a","random_b","candidate","zero_component"))
                and base["delivered_l2"]==0
                and all(abs(p[k]["delivered_l2"]/dose-1)<=.01 for k in ("random_a","random_b","candidate")))
        # Score the full-vocabulary native greedy token against the offline oracle.
        # A non-digit output or a tie must be recorded as null by the collector.
        clean_ok=clean["native_greedy_digit"]==a["final"]
        donor_ok=donor["native_greedy_digit"]==ft
        rec.update({"clean_native_fidelity":clean_ok,
                    "donor_native_fidelity":donor_ok,
                    "clean_coda_intermediate":choice(clean["coda_logp"],a["intermediate"]),
                    "clean_latent_intermediate":choice(clean["latent_logp"],a["intermediate"])})
        if not parity or not clean_ok or not donor_ok:
            rec["reason"]="physical_delivery_or_positive_control_failed"
            root_records.append(rec);continue
        # Compare candidate to strongest registered random arm by mean effect
        # versus the same zero-component baseline; do not cherry-pick rootwise.
        # For power use candidate - random_a and sham random_b - random_a.
        native=lambda r: int(r["native_greedy_digit"]==ft)
        cand_gain=native(cand)-native(ra)
        latent_gain=choice(cand["latent_logp"],it)-choice(ra["latent_logp"],it)
        coda_gain=choice(cand["coda_logp"],it)-choice(ra["coda_logp"],it)
        rec.update({"eligible":True,"reason":"passed",
                    "native_candidate_vs_zero_itt":native(cand)-native(base),
                    "native_candidate_vs_random_a":cand_gain,
                    "native_candidate_vs_random_b":native(cand)-native(rb),
                    "native_candidate_vs_random_a_itt":cand_gain,
                    "native_sham_effect":native(rb)-native(ra),
                    "latent_candidate_vs_random_a":latent_gain,
                    "coda_candidate_vs_random_a":coda_gain,
                    "coda_compatibility_delta_nats":cand["coda_logp"][it]-base["coda_logp"][it],
                    "native_compatibility_delta_nats":cand["native_logp"][ft]-base["native_logp"][ft],
                    "native_candidate_open_success":bool(native(cand)),
                    "native_random_a_open_success":bool(native(ra)),
                    "native_random_b_open_success":bool(native(rb)),
                    "native_candidate_vs_random_a_forced_digit":choice(cand["native_logp"],ft)-choice(ra["native_logp"],ft)})
        root_records.append(rec);qualified.append(rec)
    all_d=[r.get("native_candidate_vs_random_a_itt",0) for r in root_records]
    report={"scope":"development only; native full-vocabulary greedy digit primary, forced digit lens choices diagnostic",
            "n_roots":len(root_records),"n_rows":len(rows),"n_eligible":len(qualified),
            "visit":visit,"dose":dose,"roots":root_records,"native_itt":summarize(all_d),
            "qualified":{},"confirmation_authorized":False}
    if qualified:
        for field in ("native_candidate_vs_random_a","native_candidate_vs_random_b",
                      "latent_candidate_vs_random_a","coda_candidate_vs_random_a",
                      "coda_compatibility_delta_nats","native_compatibility_delta_nats"):
            report["qualified"][field]=summarize([r[field] for r in qualified])
    report["verdict"]="DEVELOPMENT_ONLY" if len(qualified)==len(root_records) else "REPAIR_DELIVERY_OR_MISSING_PANELS"
    # Emit planner input only if every root physically qualified; root independence
    # and seal are author attestations, intentionally false in the scaffold.
    if len(qualified)==len(root_records):
        report["planner_input"]={"schema_version":1,"experiment_id":"INK-CODA-01",
            "independent_unit":"generated operator structure (paired starts within root)",
            "alpha":"0.05","scientific_min_effect":"0.05","target_effect":"0.15",
            "measurement_resolution":"0.000001","sham_quantile":"0.95","sham_confidence":"0.95",
            "planned_comparisons":1,"confirm_units_planned":128,
            "pilot_from_development_only":True,"heldout_sealed":False,"units_independent":False,
            "pilot":[{"unit_id":r["root_id"],"paired_effect":str(r["native_candidate_vs_random_a"]),
                      "sham_effects":[str(r["native_sham_effect"])]} for r in qualified]}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    gen=sub.add_parser("generate")
    gen.add_argument("--seed",type=int,required=True);gen.add_argument("--count",type=int,required=True)
    gen.add_argument("--split",choices=("fit","dev","calibration"),required=True)
    gen.add_argument("--out",type=Path,required=True)
    audit=sub.add_parser("audit-archive")
    audit.add_argument("--paired",type=Path,required=True);audit.add_argument("--out",type=Path,required=True)
    s=sub.add_parser("score")
    s.add_argument("--public",type=Path,required=True);s.add_argument("--oracle",type=Path,required=True)
    s.add_argument("--rows",type=Path,required=True);s.add_argument("--out",type=Path,required=True)
    s.add_argument("--visit",type=int,choices=CORE_VISITS,default=41);s.add_argument("--dose",type=float,default=1.0)
    args=parser.parse_args()
    if args.cmd=="generate":
        p,o=generate(args.seed,args.count,args.split)
        write_json(args.out/"public.json",p);write_json(args.out/"oracle.json",o)
    elif args.cmd=="audit-archive":
        result=audit_archive(read_jsonl(args.paired))
        result["source_sha256"]=hashlib.sha256(args.paired.read_bytes()).hexdigest()
        result["archive_commit"]=ARCHIVE
        write_json(args.out,result)
    else:
        result=score(json.loads(args.public.read_text()),json.loads(args.oracle.read_text()),
                     read_jsonl(args.rows),args.visit,args.dose)
        result["rows_sha256"]=hashlib.sha256(args.rows.read_bytes()).hexdigest()
        write_json(args.out,result)
        if "planner_input" in result:
            write_json(args.out.with_name(args.out.stem+".pilot.json"),result["planner_input"])


if __name__=="__main__":
    main()
