"""Verify the stored audit trail without silently running a new experiment."""
import argparse
import hashlib
import json
from pathlib import Path
from study import HERE, BASE, OUT, V3, EV, read, digest, write, archive
from replay import IDS, ALLOWED, tasks, context, environment, programs, render, parse_axioms
from decision import receipts
from finite import search
from minimal import script
from receipts import audit as audit_logs
from bounds import generate
from decision import charge

def files():
    for f in sorted(HERE.rglob("*")):
        if f.is_file() and f.name != "manifest.json" and "__pycache__" not in f.parts:
            yield f


def manifest():
    return dict(baseline=BASE, evalmath="641088594873f15eb01d3880449c56867b6d788a",
        files={p.relative_to(HERE).as_posix():digest(p.read_bytes()) for p in files()},
        inputs={p.relative_to(V3).as_posix():digest(p.read_bytes()) for p in
            [V3/"common.py", V3/"arm3c_twingold_v4/models.py", V3/"arm3c_twingold_v4/data_dag.py",
             V3/"arm3c_twingold_v4/live_bfs_receipts.json", V3/"arm3c_twingold_v4/npu_hybrid_receipts.json",
             V3/"leandojo_gym/twingold_fqt_slice.json", V3/"leandojo_gym/resolutions_leaf_slice.json"]})


def verify():
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    graphs=read(OUT/"graphs.json")
    assert len(graphs["train"])==11 and len(graphs["validation"])==22
    assert set(graphs["train"]).isdisjoint(graphs["validation"])
    assert len(graphs["slots"])==254
    for seed in [17,29]:
        for arch in ["flat","dense","soft","add"]:
            data=read(OUT/f"{arch}-{seed}.json")
            assert set(data["cases"])==set(graphs["slots"])
            assert len(data["meta"]["loss"])==10
            assert data["meta"].get("sigma1",0)<0.92001
    gates = sorted(OUT.glob("*.fsi.json"))
    assert len(gates)==64
    for p in gates:
        s=read(p)
        assert s["registration_sha256"]==digest((OUT/"registration.json").read_bytes())
        assert s["outcomes_sha256"]==digest(p.with_name(p.name.replace(".fsi.json",".jsonl")).read_bytes())
        assert not s["sealed_readout"] and s["verdict"]!="confirmed"
    for p in sorted(OUT.glob("*.preflight.json")):
        assert read(p)["confirmation_authorized"] is False
    assert len(read(OUT/"audit.json"))==22
    for theorem in ("obstruction","iterate_same","robust","complete","witness","one_bit","leftProof","rightProof"):
        assert not parse_axioms((OUT/"Obstruction.log").read_text(),theorem)
    mini=read(OUT/"minimal.json")
    assert {(r["side"],r["action"]) for r in mini["receipts"]}=={(0,0),(0,1),(1,0),(1,1)}
    for r in mini["receipts"]:
        assert r["sha256"]==digest(script(r["side"],r["action"]))
        assert r["passed"]==(r["side"]==r["action"])
        if r["passed"]:
            assert not parse_axioms(r["log"],"godelProbe")
    observed=receipts()
    assert len(observed)==22
    if observed:
        assert generate(observed)==(OUT/"Bounds.lean").read_text(encoding="utf8")
        log=(OUT/"Bounds.log").read_text(encoding="utf8")
        for name in ("conflict","lower","covers","upper","coarse"):
            parse_axioms(log,name)
        for corpus in ("twingold","resolutions"):
            if (OUT/(corpus+".json")).exists():
                audit_logs(corpus)
        for seed in (17,29):
            decisions=read(OUT/f"decisions-{seed}.json")
            assert set(decisions["cases"])==set(observed)
            for i,row in observed.items():
                for a,r in decisions["cases"][i].items():
                    broad=a in ("breadth","equal_seconds","deep_search")
                    policy=("soft10" if a=="deep_search" else "soft1") if broad else a
                    plan=decisions["plans"][i][policy]
                    assert sorted(plan[0])==sorted(IDS)
                    seconds=decisions["cases"][i]["soft10"]["wall"] if a=="equal_seconds" else 30
                    assert charge(plan,row["attempts"],6 if broad else 1,seconds)==r
        for name,d,t,_ in tasks():
            if t["task_id"] not in observed:
                continue
            prefix,goal=context(d,t)
            env=environment(d,t)
            actions=programs(goal,"\n".join([*env.values(),prefix]))
            row=observed[t["task_id"]]
            assert row["prefix_hash"]==digest(prefix) and row["goal"]==goal
            assert row["imports"]==list(env) and set(row["attempts"])==set(IDS)
            for a,r in row["attempts"].items():
                assert actions[a]==r["tactic"]
                assert r["sha256"]==digest(render(prefix,goal,actions[a]))
                if r["status"]=="certified":
                    assert r["exit"]==0 and not set(r["axioms"])-ALLOWED
                    paths=(OUT/"certificates").glob("*/"+t["task_id"]+"-"+a+".lean")
                    assert any(digest(p.read_bytes())==r["sha256"] for p in paths)
        assert json.loads(json.dumps(search(observed)))==read(OUT/"finite.json")
        log=(OUT/"Replay.log").read_text(encoding="utf8")
        for i,w in enumerate(read(OUT/"finite.json")["witnesses"]):
            if w["separating_bits"]:
                parse_axioms(log,"restore"+str(i))
            for name in ("disjoint","feasible","blocked"):
                parse_axioms(log,name+str(i))
        for p in list(OUT.glob("oracle-*.json")):
            for r in read(p).values():
                if r["status"]=="certified":
                    assert not set(r["axioms"])-ALLOWED and r["exit"]==0
        for i,records in read(OUT/"binding.json").items():
            for a,r in records.items():
                assert digest(r["log"])==r["log_sha256"]
                if r["status"]=="certified":
                    assert digest((OUT/f"Binding-{i}-{a}.lean").read_bytes())==r["sha256"]
                    assert parse_axioms(r["log"],"godelProbe")==r["axioms"]
    print("verified",len(observed),"six-action rows,",len(search(observed)["incomplete"]),
          "censored rows,",len(gates),"gates")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    verify()
    if args.record:
        write(HERE/"manifest.json",manifest())
    assert manifest()==read(HERE/"manifest.json")
