"""Reference-only diagnostics. Never imported by any training or search code."""
import re
import time
import subprocess
import os
import argparse
from pathlib import Path
from collections import Counter
from study import OUT, ARM, archive, key, read, write, digest
from replay import context, environment, programs, render, run, tasks, build, TOKEN
from finite import success

def annotate(t, slots, rec, available):
    # Lexical comparison against the first human action. It cannot identify
    # the historical failing branch when discarded attempts were never logged.
    first = t["ground_truth_tactics"][0].strip()
    ids = set(TOKEN.findall(first))
    declared = t["used_in_file_decls"] + t.get("used_cross_module_decls", [])
    needed = sorted({x.split(".")[-1] for x in declared if x.split(".")[-1] in ids})
    missing = sorted(set(needed)-{x.split(".")[-1] for x in slots})
    head = first.split()[0]
    def label():
        if missing:
            return "missing_project_premise"
        if head not in ("simp","unfold","positivity","split_ifs","rw","apply","norm_num"):
            return "unavailable_tactic"
        if not any(x.startswith(first+"\n") or x==first for x in available.values()):
            return "argument_or_composition"
        return "later_or_alternative_unknown"
    return dict(first_reference_block_sha=digest(first), reference_head=head,
                referenced_project_premises=needed, missing=missing, first_reference_screen=label())


def report(rows):
    archived = {}
    for suite,policies in [("bfs",read(ARM/"live_bfs_receipts.json")["receipts"]),
                           ("hybrid",archive())]:
        for policy,records in policies.items():
            for r in records:
                archived.setdefault(key(r),{})[suite+"/"+policy]=dict(
                    loaded=r["loaded"],certified=r["certified"],expansions=r.get("expansions"),
                    branch_history="not recorded" if not r["certified"] else "successful tactic list only")
    gs = read(OUT/"graphs.json")["slots"]
    result = {}
    for _,d,t,old in tasks():
        i = t["task_id"]
        pre, goal = context(d,t)
        scope = "\n".join([*environment(d,t).values(),pre])
        row = rows.get(i)
        attempts = success(row) if row else None
        mark = annotate(t,gs[i],old,programs(goal,scope))
        if old["certified"]:
            prior = "certified"
        elif not old["loaded"]:
            prior = "load_failure"
        else:
            prior = "unobserved_attempts"
        rec = dict(name=t["full_name"], module=t["module"], prefix_sha=digest(pre),
                   goal=goal, slots=gs[i], prior=prior, archive=archived[key(t)], **mark)
        if row:
            rec["known_successes"]=[k for k,v in row["attempts"].items() if v["status"]=="certified"]
            rec["unknown"]=[k for k,v in row["attempts"].items() if v["status"] not in {"certified","reject"}]
        if attempts is not None:
            rec["oracle_rank"] = sorted(attempts)
            for seed in [17,29]:
                dec = read(OUT/f"decisions-{seed}.json")
                order = dec["plans"][i]["soft6"][0]
                rank = next((j+1 for j,a in enumerate(order) if a in attempts),None)
                event = ("no_success_in_grammar" if not rank else
                         "root_cutoff" if rank>1 else
                         "solved" if dec["cases"][i]["soft6"]["correct"] else "latency")
                rec[str(seed)] = dict(first_event=event, first_success_rank=rank,
                                      trigger=order[0], causal_step=0)
        result[i]=rec
    write(OUT/"audit.json",result)
    print(Counter(r["prior"] for r in result.values()))
    print(Counter(r["first_reference_screen"] for r in result.values() if r["prior"]=="unobserved_attempts"))


def oracle(corpus, transfer):
    """At most one reference replay each. Not included in any solve count."""
    folder = Path(".lake/godel01").resolve()
    os.environ["LEAN_PATH"] = str(folder)+os.pathsep+os.environ.get("LEAN_PATH","")
    os.environ["LEAN_NUM_THREADS"]="2"
    root=os.environ.get("GODEL_MATHLIB",".")
    rev=subprocess.check_output(["git","-C",root,"rev-parse","HEAD"],text=True).strip()
    dest=OUT/("oracle-"+corpus+("-transfer" if transfer else "")+".json")
    records=read(dest) if dest.exists() else {}
    for name,d,t,old in tasks():
        if name!=corpus or old["certified"] or t["task_id"] in records:
            continue
        assert transfer or d["mathlib_rev"]==rev
        build(environment(d,t),folder)
        prefix,goal=context(d,t)
        proof="\n".join(t["ground_truth_tactics"])
        if len(t["ground_truth_tactics"])>8:
            continue
        # The separate trusted source oracle admits bullet syntax and semicolon
        # combinators. It is never accepted through the production renderer.
        assert not re.search(r"\b(sorry|admit|axiom|unsafe|set_option|native_decide|run_tac)\b|#",proof)
        src=render(prefix,goal,"skip").replace("\n  skip\n#print axioms godelProbe",
                "\n"+"\n".join("  "+line for line in proof.splitlines())+"\n#print axioms godelProbe")
        r,log=run(src,folder)
        records[t["task_id"]]=dict(rev=rev,blocks=len(t["ground_truth_tactics"]),**r)
        write(dest,records)
        print(t["decl_name"],r["status"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--oracle",choices=["twingold","resolutions"])
    p.add_argument("--transfer",action="store_true")
    a=p.parse_args()
    if a.oracle:
        oracle(a.oracle,a.transfer)
    else:
        from decision import receipts
        report(receipts())
