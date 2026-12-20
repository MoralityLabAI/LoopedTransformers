"""Run in the pinned mathlib checkout. Materialize only transitive imports.

One standalone invocation per state and program, no automatic retries on
timeouts or semantic failures. Only compiler rejections count as negatives.
"""
import argparse
import os
import re
import subprocess
import time
from pathlib import Path

from study import OUT, archive, corpora, digest, key, read, write

ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
IDS = ("simp", "positive", "split", "ring", "apply", "rewrite")
TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9']*")
DECL = re.compile(r"^(?:@\[[^\]]+\]\s*)*(?:(?:private|protected|noncomputable|local)\s+)*"
                  r"(theorem|lemma|def|abbrev)\s+([A-Za-z_][A-Za-z0-9_']*)\b", re.M)
BAD = re.compile(r"(?i)\b(sorry|admit|axiom|native_decide|sorryAx|set_option|unsafe|run_tac)\b|#|[\t;](?!>)")


def parse_axioms(log, name):
    found = re.findall(r"^'([^']+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])",
                       log, flags=re.M)
    matches = [s for q, s in found if q.split(".")[-1] == name]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous axiom print")
    s = matches[0]
    axs = [] if s.startswith("does not") else [a.strip() for a in s.split("[")[1][:-1].split(",")]
    if set(axs) - ALLOWED:
        raise ValueError(axs)
    return axs


def environment(d, t):
    mods = {m["module"]: m for m in d.get("modules", [])}
    seen = {}
    def add(m):
        if m.startswith("Mathlib"):
            return
        if m not in seen:
            assert m in mods and mods[m]["dag_layer"] < t["dag_layer"] and m != t["module"]
            for dep in mods[m]["imports"]:
                add(dep)
            path = mods[m]["rel_path"]
            assert path == m.replace(".", "/") + ".lean"
            seen[m] = d["module_sources"][path]
    for m in t["imports"]:
        add(m)
    return seen


def context(d, t):
    assert t["split"] == "dev_val"
    lines = d["module_sources"][t["rel_path"]].splitlines()
    pre = lines[:t["line"]-1]
    sig = lines[t["line"]-1:t["prefix_end_line"]]
    if "inline_header_line" in t:
        sig.append(t["inline_header_line"])
    signature = "\n".join(sig)
    m = DECL.match(signature)
    assert m and m[2] == t["decl_name"] and signature.rstrip().endswith(":= by")
    assert signature.count(":= by") == 1
    goal = signature[m.end():].strip()[:-5].strip()
    prefix = "\n".join(x for x in pre if not x.strip().startswith("#print"))
    assert set(re.findall(r"^import\s+(\S+)", prefix, re.M)) == set(t["imports"])
    assert not any(name == m[2] for _, name in DECL.findall(prefix))
    return prefix, goal


def terms(s):
    return set(re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", s.replace("_", " ")))


def programs(goal, scope):
    """Six finite deterministic macro decisions. No theorem-name features."""
    ids = TOKEN.findall(goal)
    defs = {n for kind, n in DECL.findall(scope) if kind in ("def", "abbrev")}
    mentions = list(dict.fromkeys(n for n in ids if n in defs))[:3]
    ds = ", ".join(mentions)
    unfold = ("unfold " + " ".join(mentions) + "\n") if ds else ""
    hints = terms(" ".join(mentions))
    lemmas = [n for kind, n in DECL.findall(scope) if kind in ("theorem", "lemma")]
    def score(n):
        tokens = terms(n)
        return len(hints & tokens) / max(1, len(hints | tokens))
    first = max(reversed(lemmas), key=score, default=None)
    rules = mentions + ["Polynomial.derivative_add", "Polynomial.derivative_sub",
                         "Polynomial.derivative_mul"]
    return {
        "simp": "simp" + (" [" + ds + "]" if ds else ""),
        "positive": unfold + "positivity",
        "split": unfold + "split_ifs <;> positivity",
        "ring": "simp only [" + ", ".join(rules) + "]\nring",
        "apply": unfold + ("apply " + first if first else "assumption"),
        "rewrite": ("rw [" + mentions[0] + "]\nnorm_num") if ds else "norm_num",
    }


def render(prefix, goal, tactic):
    if BAD.search(tactic):
        raise ValueError(tactic)
    text = prefix + "\ntheorem godelProbe " + goal + " := by\n"
    return text + "".join("  " + x + "\n" for x in tactic.splitlines()) + "#print axioms godelProbe\n"


def classify(r, src):
    if r is None:
        return "timeout", []
    if not r.returncode:
        try:
            return "certified", parse_axioms(r.stdout, "godelProbe")
        except ValueError:
            return "invalid-certificate", []
    errors = re.findall(r"^.*?\.lean:(\d+):\d+: error(.*)$", r.stdout, re.M)
    head, proof = src.split("theorem godelProbe ", 1)
    by_line = head.count("\n")+1+proof.split(":= by", 1)[0].count("\n")
    # Lean attaches residual goals to the 'by' token, including on single-line headers.
    syntax_failure = any(int(n) < by_line or
                         (int(n)==by_line and msg.strip() != ": unsolved goals")
                         for n,msg in errors)
    if r.returncode != 1 or not errors or syntax_failure or re.search(
            "heartbeat|timeout|maximum recursion|stack overflow|out of memory|panic|unknown module",
            r.stdout, re.I):
        return "unknown", []
    return "reject", []


def run(src, folder):
    path = folder / "Check.lean"
    path.write_text(src, encoding="utf8")
    start = time.perf_counter()
    try:
        r = subprocess.run(["lake", "env", "lean", str(path)], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, encoding="utf8", timeout=180)
    except subprocess.TimeoutExpired:
        r = None
    seconds = time.perf_counter()-start
    status, axs = classify(r, src)
    log = "" if r is None else r.stdout.replace(str(folder), ".")
    errors = [x for x in log.splitlines() if "error" in x or "depends on" in x]
    return dict(status=status, axioms=axs, wall=round(seconds, 6), sha256=digest(src),
                exit=r.returncode if r else None, diagnostic=(errors or [log])[0][:280],
                log_sha256=digest(log)), log


def tasks():
    rows = {key(t): t for t in archive()["LCGRT-v4-Full+NPU"]}
    for corpus, d in corpora():
        for t in d["tasks"]:
            if key(t) in rows:
                yield corpus, d, t, rows[key(t)]


def build(env, folder):
    for name, text in env.items():
        src = Path(name.replace(".", "/") + ".lean")
        obj = folder / src.with_suffix(".olean")
        if obj.exists():
            assert src.read_text(encoding="utf8") == text
            continue
        assert not src.exists() or src.read_text(encoding="utf8") == text
        src.parent.mkdir(parents=True, exist_ok=True)
        obj.parent.mkdir(parents=True, exist_ok=True)
        src.write_text(text, encoding="utf8")
        print("building", name, flush=True)
        subprocess.run(["lake", "env", "lean", "-o", str(obj), str(src)], check=True, timeout=180)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus", choices=["resolutions", "twingold"])
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    folder = Path(".lake/godel01").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["LEAN_PATH"] = str(folder) + os.pathsep + os.environ.get("LEAN_PATH", "")
    os.environ["LEAN_NUM_THREADS"] = "2"
    root = os.environ.get("GODEL_MATHLIB", ".")
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    version = subprocess.check_output(["lake", "env", "lean", "--version"], text=True).strip()
    out = OUT / (args.corpus + ("-transfer" if args.transfer else "") + ".json")
    table = read(out) if out.exists() else dict(rev=rev, version=version, cases={})
    assert table["rev"] == rev and table["version"] == version
    for corpus, d, t, old in tasks():
        if corpus != args.corpus:
            continue
        if not args.transfer:
            assert rev == d["mathlib_rev"] and d["toolchain"].split(":v")[1] in version
        t0 = time.perf_counter()
        prefix, goal = context(d, t)
        env = environment(d, t)
        actions = programs(goal, "\n".join([*env.values(), prefix]))
        feature_seconds = time.perf_counter()-t0
        build(env, folder)
        rec = table["cases"].setdefault(t["task_id"], dict(name=t["full_name"], module=t["module"],
                   goal=goal, prefix_hash=digest(prefix), imports=list(env), features_s=feature_seconds,
                   attempts={}))
        for a, tac in actions.items():
            src = render(prefix, goal, tac)
            if a in rec["attempts"]:
                assert digest(src) == rec["attempts"][a]["sha256"]
                continue
            result, log = run(src, folder)
            (folder / (t["task_id"]+"-"+a+".log")).write_text(log)
            rec["attempts"][a] = dict(tactic=tac, **result)
            print(t["decl_name"], a, result["wall"], result["status"], result["diagnostic"], flush=True)
            write(out, table)
            if result["status"] == "certified":
                dst = OUT / "certificates" / out.stem
                dst.mkdir(exist_ok=True, parents=True)
                (dst / (t["task_id"]+"-"+a+".lean")).write_text(src, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
