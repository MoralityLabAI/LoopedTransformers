"""Compare binder renderers on the same plans, then evaluate the remaining formation stream."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_focus.kernel import Kernel, digest
from lcgrt_v3.lean_focus.trial import same
from lcgrt_v3.lean_router.split import read

from .binding import prove, registry
from .learn import Controller
from .policy import proof, verdict
from .screen import attempt, source
from .service import reply
from .snapshot import select
from .trial import append, lines


def compare(t, plans, allowed, call):
    table = {}
    programs = {}
    results = {}
    for mode in ("original", "corrected"):
        path = []
        win = None
        for p in plans:
            body = proof(t, p, "mesh") if mode == "original" else prove(t, p, allowed)
            src = source(t, body)
            sid = digest(src)
            if sid in path:
                continue
            if sid not in table:
                table[sid] = call(src)
            path.append(sid)
            if verdict(t, table[sid]):
                win = sid
                programs[sid] = src
                break
        results[mode] = {"calls": path, "proof": win}
    return {"key": t["key"], "plans": plans, "trials": table, "results": results}, programs


def run(root, verify=False):
    from contextlib import nullcontext

    out = root / "join"
    tasks = select(root)
    if tasks != read(out / "tasks.json") or tasks[:180] != read(out / "panel.json"):
        raise ValueError("Different stream")
    ctl = Controller(root)
    allowed = registry(root)
    dest = out / "repair"
    if not verify:
        dest.mkdir()
    path = dest / "paired.jsonl"
    logs = iter(lines(path)) if verify else None
    previous = lines(out / "traces.jsonl")
    programs = {}
    stats = []
    writer = nullcontext(None) if verify else path.open("xb")
    with writer as f, nullcontext(None) if verify else Kernel() as k:
        for i, t in enumerate(tasks[120:]):
            plans = reply(ctl, t["goals"][1:])["plans"]["mesh"]
            old = previous[i] if i < len(previous) else None
            log = next(logs) if verify else None

            def call(src, cached=old, saved=log):
                sid = digest(src)
                if cached and sid in cached["trials"]:
                    return cached["trials"][sid]
                if saved is not None:
                    return saved["trials"][sid]
                return attempt(k, src)

            rec, texts = compare(t, plans, allowed, call)
            if old and rec["results"]["original"]["calls"] != old["modes"]["mesh"]["calls"]:
                raise ValueError("Changed reference")
            if verify:
                if rec != log:
                    raise ValueError("Wrong paired trace")
            else:
                append(f, rec)
            programs.update(texts)
            stats.append([int(v["proof"] is not None) for v in rec["results"].values()])
            if (i + 1) % 20 == 0:
                print("paired", i + 1)
    if verify and next(logs, None) is not None:
        raise ValueError("Extra trial")
    counts = {}
    for name, subset in (("development", stats[:60]), ("additional", stats[60:])):
        counts[name] = {
            "n": len(subset),
            "old": sum(a for a, b in subset),
            "new": sum(b for a, b in subset),
            "gains": subset.count([0, 1]),
            "losses": subset.count([1, 0]),
        }
    print(counts)
    same(dest / "summary.json", counts, verify)
    data = (
        "import Mathlib\n\n"
        + "\n".join(
            "namespace Pair_" + sid[:16] + "\n" + s + "end Pair_" + sid[:16] + "\n"
            for sid, s in programs.items()
        )
    ).encode()
    if not verify:
        with (dest / "BindingProofs.lean").open("xb") as f:
            f.write(data)
    if (dest / "BindingProofs.lean").read_bytes() != data:
        raise ValueError("Changed program")
    print("proofs", len(programs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", action="store_true")
    run(**vars(ap.parse_args()))
