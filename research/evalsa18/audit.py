import re,sys
from pathlib import Path
s=Path(sys.argv[1]).read_text()
m=re.findall(r"'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",s)
expected={"EVALSA18."+n for n in ("precision_mono","quantization_residual","bellman_path","nonanticipative_lower","replay_cost_dominance")}
assert {n for n,_ in m}==expected and len(m)==len(expected),m
for n,a in m:
    assert not ({x.strip() for x in a.split(",") if x.strip()}-{"propext","Classical.choice","Quot.sound"}),(n,a)
assert not re.search(r"\b(sorryAx|Lean\.ofReduceBool)\b",s)
print("PASS: five precision planning theorems; standard foundational axioms only")
