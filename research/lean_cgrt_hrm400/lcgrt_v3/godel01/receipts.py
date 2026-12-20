"""Preserve normalized Lean logs. Reclassify without retrying any probe."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from study import OUT, read, digest, write
from replay import tasks, context, render, classify


def audit(corpus, folder=None):
    path = OUT/(corpus+".json")
    table = read(path)
    logs_path = OUT/(corpus+"-compiler.json")
    logs = read(logs_path) if logs_path.exists() else {}
    for name,d,t,old in tasks():
        if name != corpus:
            continue
        i = t["task_id"]
        prefix,goal=context(d,t)
        row=table["cases"][i]
        for a,r in row["attempts"].items():
            label=i+"-"+a
            if folder is not None:
                logs[label]=(folder/(label+".log")).read_text(encoding="utf8")
            log=logs[label]
            src=render(prefix,goal,r["tactic"])
            assert digest(src)==r["sha256"] and digest(log)==r["log_sha256"]
            proc=None if r["exit"] is None else SimpleNamespace(stdout=log,returncode=r["exit"])
            status,axs=classify(proc,src)
            if status!=r["status"]:
                if folder is None or (r["status"],status)!=("unknown","reject"):
                    raise ValueError((i,a,r["status"],status))
                print("residual goals",label,r["diagnostic"])
                r["original_status"]=r["status"]
                r["status"]=status
            assert axs==r["axioms"]
    if folder is not None:
        write(logs_path,logs)
        write(path,table)
    print(corpus,len(logs),"logs checked")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("--folder",type=Path)
    a=p.parse_args()
    audit(a.corpus,a.folder)
