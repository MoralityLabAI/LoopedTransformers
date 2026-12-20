"""Adaptive follow-up, development only. Paired instantiation on absolute sums."""
import re
import os
from pathlib import Path

from replay import context, tasks, render, run, DECL
from study import OUT, write


def pair(prefix, goal):
    # Match a visible sum evaluation with a visible absolute bound on its RHS head.
    # Use only this module's earlier signatures and explicit binder names.
    shape = re.search(r"\|∑\s+\w+\s*:\s*(\w+),\s*(\w+)\s+[^|]*\|\s*≤\s*1",goal)
    if not shape:
        return None
    field, head = shape.groups()
    candidates = []
    for m in DECL.finditer(prefix):
        if m[1] not in ("theorem","lemma"):
            continue
        sig = prefix[m.end():].split(":= by",1)[0]
        if len(sig) <= 900:
            candidates.append((m[2],sig))
    for lemma,sig in reversed(candidates):
        eq = re.search(r"∑\s+\w+\s*:\s*"+field+r",\s*"+head+r"\s+[^=]*=\s*-(\w+)",sig)
        if not eq:
            continue
        bound = next((name for name,s in candidates if
                      re.search(r"\|"+eq[1]+r"\s+[^|]*\|\s*≤\s*1",s)),None)
        if bound is None:
            continue
        params = re.findall(r"\(([\w' ]+)\s*:\s*([^()]+)\)", sig.split("∑")[0])
        if not params or not all(f"({n}: {ty})" in goal for n,ty in params):
            continue
        args = " ".join([field]+[n.strip() for n,ty in params])
        suffix = ", abs_neg]\napply "+bound
        return {"bare":"rw ["+lemma+suffix, "bound":"rw ["+lemma+" "+args+suffix}
    return None


def main():
    folder = Path(".lake/godel01").resolve()
    os.environ["LEAN_PATH"] = str(folder)+os.pathsep+os.environ.get("LEAN_PATH","")
    os.environ["LEAN_NUM_THREADS"]="2"
    rows = {}
    for corpus,d,t,_ in tasks():
        prefix,goal=context(d,t)
        actions=pair(prefix,goal)
        if not actions:
            continue
        assert corpus=="twingold"
        rec = {}
        for a,tac in actions.items():
            src=render(prefix,goal,tac)
            r,log=run(src,folder)
            rec[a]=dict(tactic=tac,log=log,**r)
            print(t["task_id"],a,r,flush=True)
            if r["status"]=="certified":
                (OUT/f"Binding-{t['task_id']}-{a}.lean").write_text(src,encoding="utf8",newline="\n")
        rows[t["task_id"]]=rec
    write(OUT/"binding.json",rows)


if __name__=="__main__":
    main()
