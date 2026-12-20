"""Retrospective one-bit ablation. No outcomes are consulted for routing.

Selected on d79e1e7d1fb07132 / dbce98b695758d38 after the first nine
complete TwinGold tables arrived. Subsequent roots remain development-only.
"""
from decision import receipts, order, charge, paired, summarize
from finite import observations
from study import OUT, gate, write
from replay import IDS
from time import perf_counter_ns

PAIR = ("d79e1e7d1fb07132","dbce98b695758d38")


def route(goal, mode):
    op, bits=observations(goal)
    if op!="≤":
        return order(goal,None)
    value={"masked":False, "restore":bits["abs"], "swap":not bits["abs"]}[mode]
    top="apply" if value else "positive"
    return [top]+[a for a in IDS if a!=top]


def main():
    rows=receipts()
    modes=["masked","restore","swap"]
    raw={}
    for i,r in rows.items():
        raw[i]={}
        for mode in modes:
            start=perf_counter_ns()
            actions=route(r["goal"],mode)
            seconds=(perf_counter_ns()-start)*1e-9+r["features_s"]
            raw[i][mode]=charge((actions,seconds),r["attempts"])
    summary={}
    for group, ids in [("pair",PAIR),("others",[i for i in raw if i not in PAIR]),("all",list(rows))]:
        summary[group]={m:summarize([raw[i][m] for i in ids]) for m in modes}
        x,y = [[raw[i][m]["correct"] for i in ids] for m in ("restore","masked")]
        summary[group]["paired"]=paired(x,y)
    for base in ("masked","swap"):
        gate("bit-vs-"+base,[dict(case_id=i,root_id=r["module"],
              candidate_correct=raw[i]["restore"]["correct"],control_correct=raw[i][base]["correct"])
              for i,r in rows.items()])
    write(OUT/"bit.json",dict(raw=raw,summary=summary))
    print(summary)


if __name__=="__main__":
    main()
