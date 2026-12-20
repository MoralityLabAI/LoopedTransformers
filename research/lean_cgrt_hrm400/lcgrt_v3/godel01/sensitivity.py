"""Bounds under censored outcomes, never filling in a timeout as a fact."""
from collections import defaultdict
from itertools import combinations
from decision import receipts, charge, paired, summarize
from finite import observations
from study import OUT, write, gate

def enumerate_dict(table, obs):
    features=sorted(next(iter(obs.values()))[1])
    counts=[]
    for n in range(len(features)+1):
        good=[]
        tried=0
        for bits in combinations(features,n):
            bins=defaultdict(list)
            for i,acts in table.items():
                op,values=obs[i]
                bins[(op,*(values[b] for b in bits))].append(acts)
            tried+=1
            if all(set.intersection(*g) for g in bins.values()):
                good.append(bits)
        counts.append(dict(size=n,tried=tried,solutions=good))
        if good:
            break
    return counts


def route(obs, mode):
    op,bits=obs
    if op not in ("≤","="):
        return "simp"
    # Fixed decoder for every intervention. No labels enter the router.
    v={"coarse":False,"count":bits["many_ids"],"swap_count":not bits["many_ids"],
       "contextual":bits["abs"] if op=="≤" else bits["derivative"]}[mode]
    return (("positive","apply") if op=="≤" else ("rewrite","ring"))[v]


def main():
    from time import perf_counter_ns
    rows=receipts()
    obs={i:observations(r["goal"]) for i,r in rows.items()}
    known={}
    possible={}
    for i,row in rows.items():
        k={a for a,r in row["attempts"].items() if r["status"]=="certified"}
        u={a for a,r in row["attempts"].items() if r["status"] not in ("reject","certified")}
        if k:
            known[i]=k
            possible[i]=k|u
    result={"sufficient":enumerate_dict(known,obs),"optimistic":enumerate_dict(possible,obs)}
    result["censored"]={i:sorted(t-known[i]) for i,t in possible.items() if t!=known[i]}
    raw={}
    modes=["coarse","count","swap_count","contextual"]
    for i,r in rows.items():
        raw[i]={}
        for mode in modes:
            t=perf_counter_ns()
            a=route(observations(r["goal"]),mode)
            dt=(perf_counter_ns()-t)*1e-9+r["features_s"]
            raw[i][mode]=charge(([a],dt),r["attempts"])
    result["raw"]=raw
    result["costs"]={m:summarize([x[m] for x in raw.values()]) for m in modes}
    result["pairs"]={}
    for a,b in [("count","coarse"),("count","swap_count"),("contextual","count")]:
        cases=[dict(case_id=i,root_id=rows[i]["module"],candidate_correct=x[a]["correct"],
                    control_correct=x[b]["correct"]) for i,x in raw.items()]
        gate("adaptive-"+a+"-"+b,cases)
        result["pairs"][a+"-"+b]=paired([r["candidate_correct"] for r in cases],
                                          [r["control_correct"] for r in cases])
    write(OUT/"sensitivity.json",result)
    print(result["sufficient"],result["optimistic"],result["costs"],result["pairs"])


if __name__=="__main__":
    main()
