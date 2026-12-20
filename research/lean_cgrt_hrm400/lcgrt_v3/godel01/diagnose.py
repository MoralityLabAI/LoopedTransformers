"""Scoring-only root retrieval endpoints. No traces flow back to policy.py."""
from collections import Counter, defaultdict
from study import OUT, read, write, corpora, pilot, gate
from replay import TOKEN
from decision import ARMS, CONTRASTS


def labels(t):
    ids = set(TOKEN.findall(t["ground_truth_tactics"][0]))
    referenced = t["used_in_file_decls"] + t.get("used_cross_module_decls", [])
    return sorted({x.split(".")[-1] for x in referenced} & ids)


def probe(seed):
    slots = read(OUT/"graphs.json")["slots"]
    models = defaultdict(dict)
    for arm in ("flat","add","dense","soft"):
        for i,d in read(OUT/f"{arm}-{seed}.json")["cases"].items():
            models[i].update(d)
    rows = {}
    for name, source in corpora():
        for t in source["tasks"]:
            if t["split"] != "dev_val":
                continue
            i = t["task_id"]
            refs = labels(t)
            candidates = {a.split(".")[-1] for a in slots[i]}
            hits = {arm:int(models[i][arm][1].split(".")[-1] in refs) for arm in ARMS}
            rows[i]=dict(module=t["module"], name=t["full_name"], references=refs,
                visible=sorted(candidates.intersection(refs)), hits=hits)
    assert len(rows)==254
    write(OUT/f"retrieval-{seed}.json",rows)
    # Positive support is frozen across all methods, even if there is no visible target.
    active = {i:r for i,r in rows.items() if r["references"]}
    for a,b in CONTRASTS[:7]:
        gate(f"lexical-{seed}-{a}-{b}",[dict(case_id=i,root_id=r["module"],
               candidate_correct=r["hits"][a],control_correct=r["hits"][b]) for i,r in active.items()])
    for a,b,sham in [("soft6","dense6","shuffled6"), ("bind6","soft6","sham6")]:
        groups = defaultdict(list)
        for i,row in active.items():
            h = row["hits"]
            groups[row["module"]].append((h[a]-h[b],h[sham]-h[b]))
        pilot(f"lexical-pilot-{seed}-{a}",groups)
    counts = {a:sum(r["hits"][a] for r in active.values()) for a in ARMS}
    events = {}
    examples = {}
    for arch in ("soft","dense","add"):
        for j,k in [(1,3),(3,6),(6,10),(1,10)]:
            old,new = arch+str(j),arch+str(k)
            pairs = defaultdict(list)
            for i,r in active.items():
                x,y = r["hits"][old],r["hits"][new]
                if y:
                    event = "retained" if x else "recovered"
                elif x:
                    event = "lost"
                else:
                    event = "repeated_miss" if models[i][old][1]==models[i][new][1] else "changed_miss"
                pairs[event].append(i)
            events[old+"-"+new] = {e:len(ids) for e,ids in pairs.items()}
            examples[old+"-"+new] = {e:min(ids) for e,ids in pairs.items()}
    summary = dict(referenced=len(active), visible=sum(bool(r["visible"]) for r in active.values()),
                   modules=len({r["module"] for r in active.values()}), counts=counts,
                   transitions=events, first_by_id=examples)
    write(OUT/f"lexical-summary-{seed}.json",summary)
    print(summary["referenced"],summary["visible"],summary["modules"],counts,events["soft1-soft10"])


if __name__ == "__main__":
    for s in (17,29):
        probe(s)
