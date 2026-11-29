import re,sys
from pathlib import Path
s=Path(sys.argv[1]).read_text()
m=re.findall(r"'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",s)
expected={"EVALSA16."+n for n in ("obsEq_current","obsEq_step","obsEq_equivalence","code_transition_well_defined","code_replay","common_shock_difference","finite_code_bound")}
assert {n for n,_ in m}==expected and len(m)==len(expected),m
for n,a in m:
    assert not ({x.strip() for x in a.split(",") if x.strip()}-{"propext","Classical.choice","Quot.sound"}),(n,a)
assert not re.search(r"\b(sorryAx|Lean\.ofReduceBool)\b",s)
print("PASS: seven controlled observability theorems; standard foundational axioms only")
