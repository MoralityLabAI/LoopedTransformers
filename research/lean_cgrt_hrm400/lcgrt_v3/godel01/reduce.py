"""Two bare/full controls and four development-only follow-ups.

One count is the number of explicit *values*, not a bit count.
"""
from bind_probe import pair, context, tasks, run, render, Path, os, OUT, write
from study import read

def variants(p):
    term, suffix = p["bound"][4:].split(",",1)
    lemma,*args=term.split()
    assert len(args)==4
    def use(vals):
        return "rw ["+lemma+" "+" ".join(vals)+","+suffix
    return {"all_holes":use(["_"]*4),
            "proof_only":use(["_",args[1],"_","_"]),
            "erase_proof":use([args[0],"_",*args[2:]]),
            "one_more_step":p["bare"]+"\nassumption"}


if __name__=="__main__":
    folder=Path(".lake/godel01").resolve()
    os.environ["LEAN_PATH"]=str(folder)+os.pathsep+os.environ.get("LEAN_PATH","")
    os.environ["LEAN_NUM_THREADS"]="2"
    records=read(OUT/"binding.json")
    for name,d,t,_ in tasks():
        prefix,goal=context(d,t)
        p=pair(prefix,goal)
        if not p:
            continue
        rec=records[t["task_id"]]
        for a,tac in variants(p).items():
            src=render(prefix,goal,tac)
            r,log=run(src,folder)
            print(a,r["status"],r["wall"],r["diagnostic"],flush=True)
            rec[a]=dict(tactic=tac,log=log,**r)
            if r["status"]=="certified":
                (OUT/f"Binding-{t['task_id']}-{a}.lean").write_text(src,encoding="utf8",newline="\n")
    write(OUT/"binding.json",records)
