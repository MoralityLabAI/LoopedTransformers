"""A checker-exhaustive two-state control for the first-decision question."""
import subprocess
import tempfile
import time
from pathlib import Path
from study import HERE, OUT, write, digest
from replay import parse_axioms


def script(side, action):
    assert side in (0,1) and action in (0,1)
    hypothesis = ("P","Q")[side]
    branch = ("left","right")[action]
    return (f"import Init\ntheorem godelProbe (P Q : Prop) (h : {hypothesis}) : P ∨ Q := by\n"
            f"  {branch}\n  exact h\n#print axioms godelProbe\n")


def check():
    rs = []
    with tempfile.TemporaryDirectory() as td:
        path = Path(td)/"Minimal.lean"
        for side in range(2):
            for action in range(2):
                src = script(side,action)
                path.write_text(src,encoding="utf8")
                t = time.perf_counter()
                proc = subprocess.run(["lake","env","lean",str(path)], text=True, cwd=HERE,
                                      capture_output=True,timeout=180)
                dt = time.perf_counter()-t
                log = (proc.stdout+proc.stderr).replace(str(path),"Minimal.lean")
                passed = proc.returncode==0
                if passed:
                    assert parse_axioms(log,"godelProbe")==[]
                elif proc.returncode!=1 or "type mismatch" not in log.lower():
                    raise RuntimeError(log)
                assert passed==(side==action)
                rs.append(dict(side=side,action=action,passed=passed,seconds=dt,
                               sha256=digest(src),log=log,exit=proc.returncode))
    modes = {"masked":[0,0],"bit":[0,1],"flipped":[1,0],"breadth":[0,0]}
    costs = {}
    for name,choices in modes.items():
        hits=[]
        for side,choice in enumerate(choices):
            row = rs[2*side+choice]
            trace = [row]
            if name=="breadth" and not row["passed"]:
                trace.append(rs[2*side+1-choice])
            hits.append(dict(solved=trace[-1]["passed"],calls=len(trace),
                             seconds=sum(x["seconds"] for x in trace)))
        costs[name]=hits
    write(OUT/"minimal.json",dict(receipts=rs,arms=costs))
    print(costs)


if __name__=="__main__":
    check()
