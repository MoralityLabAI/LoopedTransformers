"""Decision experiment over precompiled fixed independent Lean action receipts.

No routing function can read an outcome. All calls, including unsuccessful
ones, are charged at the measured standalone latency in a common cost table.
"""
import statistics
import time
from collections import Counter, defaultdict

from finite import formal, observations, search, success
from replay import IDS
from study import OUT, archive, gate, pilot, read, write

ARMS = ("flat4", "add6", "dense6", "soft6", "shuffled6", "bind6", "sham6",
        "soft1", "soft3", "soft10", "dense1", "dense3", "dense10", "add1", "add3", "add10")
CONTRASTS = [("dense6","flat4"),("dense6","add6"),("soft6","dense6"),
             ("soft6","shuffled6"),("bind6","soft6"),("bind6","sham6"),
             ("soft10","soft1"),("soft10","breadth"),("dense6","syntax"),
             ("soft10","equal_seconds"),("deep_search","breadth")]


def order(goal, output):
    kind, bits = observations(goal)
    if output is None:
        first = ("ring" if bits["derivative"] else "positive" if kind in ["≤","<"]
                 else "simp")
        return [first] + [a for a in IDS if a != first]
    fam, premise, _, _ = output
    # Fixed family-to-program routing. Differentiate arithmetic siblings
    # using a public operator. Tie breaks follow the declared grammar order.
    algebra = bits["derivative"] or (kind=="=" and bits["mul"] and bits["add"])
    arith = "ring" if algebra else "positive"
    scores = {"simp":fam[3], "rewrite":fam[1], "split":fam[5]+0.25*fam[4],
              "apply":fam[2]+0.25*fam[0], arith:fam[6],
              ("positive" if algebra else "ring"):0.45*fam[6]}
    if premise and premise in goal:
        scores["rewrite"] += 0.1
    return sorted(IDS, key=lambda a:-scores[a])


def schedule(goal, output, features, shared):
    start = time.perf_counter_ns()
    ids = order(goal,output)
    seconds = (time.perf_counter_ns()-start+(output[-1] if output else 0))*1e-9
    return ids, seconds + features + (shared if output else 0.)


def charge(plan, attempts, cap=1, seconds=30.):
    ids, t = plan
    calls = 0
    trace = []
    won = False
    for name in ids[:cap]:
        if t >= seconds:
            break
        row = attempts[name]
        t += row["wall"]
        calls += 1
        trace.append(name)
        if row["status"] == "certified" and t <= seconds:
            won = True
            break
    return dict(correct=int(won), calls=calls, trace=trace, wall=min(seconds,t),
                censored=t>seconds)


def paired(xs,ys):
    return dict(w=sum(x>y for x,y in zip(xs,ys)), l=sum(x<y for x,y in zip(xs,ys)),
                ties=sum(x==y for x,y in zip(xs,ys)))


def summarize(rs):
    return dict(solves=sum(r["correct"] for r in rs), calls=sum(r["calls"] for r in rs),
                seconds=round(sum(r["wall"] for r in rs),4),
                median_s=round(statistics.median(r["wall"] for r in rs),4),
                timed_out=sum(r["censored"] for r in rs))


def evaluate(rows, seed):
    gs = read(OUT/"graphs.json")
    amortized = gs["graph_seconds_including_train"]/len(gs["slots"])
    outputs = defaultdict(dict)
    for arch in ["flat","add","soft","dense"]:
        for i, rec in read(OUT/f"{arch}-{seed}.json")["cases"].items():
            outputs[i].update(rec)
    plans, raw = {}, {}
    for i,row in rows.items():
        assert set(row["attempts"]) == set(IDS)
        plans[i] = {arm:schedule(row["goal"], outputs[i].get(arm),row["features_s"],amortized)
                    for arm in (*ARMS,"syntax")}
        assert all(a in outputs[i] for a in ARMS)
        raw[i] = {a:charge(p,row["attempts"]) for a,p in plans[i].items()}
        raw[i]["breadth"] = charge(plans[i]["soft1"],row["attempts"],6)
        # Reinvest the actual K10 elapsed allowance, or give both 6 calls and 30 s.
        raw[i]["equal_seconds"] = charge(plans[i]["soft1"],row["attempts"],6,
                                           raw[i]["soft10"]["wall"])
        raw[i]["deep_search"] = charge(plans[i]["soft10"],row["attempts"],6)
    write(OUT/f"decisions-{seed}.json",dict(plans=plans,cases=raw))
    result = {}
    for a,b in CONTRASTS:
        tag = f"{seed}-{a}-{b}"
        xs = [raw[i][a]["correct"] for i in rows]
        ys = [raw[i][b]["correct"] for i in rows]
        result[tag] = paired(xs,ys)
        gate(tag,[dict(case_id=i,root_id=rows[i]["module"],candidate_correct=x,control_correct=y)
                  for i,x,y in zip(rows,xs,ys)])
    for a,b,sham in [("soft6","dense6","shuffled6"), ("bind6","soft6","sham6")]:
        groups = defaultdict(list)
        for i,r in rows.items():
            data = raw[i]
            groups[r["module"]].append(tuple(data[j]["correct"]-data[b]["correct"] for j in (a,sham)))
        pilot(f"pilot-{seed}-{a}", groups)
    frontier = {}
    for a in ("equal_seconds","deep_search","breadth"):
        frontier[a]=summarize([raw[i][a] for i in rows])
    for arm in (*ARMS,"syntax"):
        for cap, seconds in [(1,30),(2,30),(3,30),(6,30),(6,10),(6,60)]:
            rs = [charge(plans[i][arm],rows[i]["attempts"],cap,seconds) for i in rows]
            frontier[f"{arm}-{cap}-{seconds}"] = summarize(rs)
    full = {t["full_name"]:int(t["certified"]) for t in archive()["LCGRT-v4-Full+NPU"] if t["loaded"]}
    common = [i for i,r in rows.items() if r["name"] in full]
    historical = {a:paired([raw[i][a]["correct"] for i in common],
                           [full[rows[i]["name"]] for i in common]) for a in (*ARMS,"syntax","breadth")}
    matched = {}
    if len(common)==20 and len(rows)>20:
        for a,b in CONTRASTS:
            tag=f"loaded-{seed}-{a}-{b}"
            outcomes=[dict(case_id=i,root_id=rows[i]["module"],
                      candidate_correct=raw[i][a]["correct"],control_correct=raw[i][b]["correct"])
                      for i in common]
            gate(tag,outcomes)
            matched[tag]=paired([r["candidate_correct"] for r in outcomes],
                                [r["control_correct"] for r in outcomes])
    loaded_cost = {a:summarize([raw[i][a] for i in common]) for a in
                   (*ARMS,"syntax","breadth","equal_seconds","deep_search")}
    # Only interpret after gate and preflight receipts have been generated.
    paths = defaultdict(dict)
    for i,r in rows.items():
        ok = success(r)
        if ok is None:
            continue
        for arch in ("soft","dense","add"):
            history = []
            prev = None
            for k in [1,3,6,10]:
                a = arch+str(k)
                act = plans[i][a][0][0]
                valid = act in ok
                if prev is None:
                    event = "initial"
                elif valid:
                    event = "retained" if prev[1] else "corrected"
                elif prev[1]:
                    event = "lost"
                else:
                    event = "repeated_error" if act==prev[0] else "changed_error"
                history.append([k,act,valid,event,outputs[i][a][1]])
                prev = (act,valid)
            paths[arch][i] = history
    transitions = {a:dict(Counter(h[3] for seq in data.values() for h in seq[1:]))
                   for a,data in paths.items()}
    write(OUT/f"summary-{seed}.json",dict(n=len(rows), paired=result, frontier=frontier,
          historical_n=len(common), historical_unmatched=historical, paths=paths, transitions=transitions,
          loaded_paired=matched, loaded_cost=loaded_cost))


def receipts():
    rows = {}
    for name in ("twingold","resolutions","resolutions-transfer"):
        path = OUT/(name+".json")
        if path.exists():
            for i,r in read(path)["cases"].items():
                if set(r["attempts"]) == set(IDS) and i not in rows:
                    rows[i] = r
    return rows


if __name__ == "__main__":
    data = receipts()
    if not data:
        raise SystemExit("no complete receipts")
    result = search(data)
    write(OUT/"finite.json", result)
    formal(result)
    for seed in (17,29):
        evaluate(data,seed)
