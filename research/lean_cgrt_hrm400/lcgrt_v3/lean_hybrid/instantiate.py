"""Try a retrieved implication with an available instance and a short list of rewrites.

The grammar is a proposal filter for trusted Lean source. Text matching never
certifies a proof. Every attempt is independently compiled in the original prefix.
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_mesh.audit import check, read
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .alignment import propose
from .fit import Retriever
from .score import queries
from .service import entries


def attempts(folder, packets=None, custom=None):
    if custom:
        p = custom_problem(custom)
        model = Retriever(folder / "branch24", folder / "printable.jsonl", folder / "typed")
        ranked = model.rankings(p.name, p.header)["loop"]
        yield p, propose(p.header, entries(model.lib, ranked))
        return
    groups = queries(folder)
    saved = read(packets / "predictions.json")
    if [(r["group"], r["key"]) for r in saved if r["mode"] == "loop"] != [
        (g, k) for g, v in groups.items() for k in v
    ]:
        raise ValueError("Mismatched predictions")
    for r in saved:
        if r["mode"] == "loop":
            p = groups[r["group"]][r["key"]]
            yield p, propose(p.header, r["items"])


def run(folder, out, packets=None, custom=None):
    if bool(custom) == bool(packets):
        raise ValueError("Use exactly one source, --packets or --custom")
    jobs = list(attempts(folder, packets, custom))
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "plan.json",
        [{"task": p.key, "prefix": digest(p.prefix), "proposals": options} for p, options in jobs],
    )
    rows = []
    with ExitStack() as stack:
        gym = None
        for p, options in jobs:
            row = {"task": p.key, "name": p.name, "certificates": [], "proof": []}
            if options and gym is None:
                gym = stack.enter_context(LeanDojoPantographGym(config()))
                save(out / "versions.json", {k: v for k, v in gym.ping().items() if k.endswith("version")})
            for item in options:
                script = [item["tactic"]]
                source = source_for(p, script)
                result = gym.certify_proof(
                    "", script, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports
                )
                matched = accept(result, source)
                row["certificates"].append({"proposal": item, "matched": matched, **asdict(result)})
                print(p.key, matched, result.reason[:220], flush=True)
                if matched:
                    row["proof"] = script
                    (out / f"{p.key}.lean").write_bytes(source.encode())
                    break
            rows.append(row)
    save(out / "summary.json", rows)
    print(
        "Statements",
        len(rows),
        "proposed",
        sum(bool(r["certificates"]) for r in rows),
        "certified",
        sum(bool(r["proof"]) for r in rows),
    )


def audit(folder, out, packets=None, custom=None):
    jobs = list(attempts(folder, packets, custom))
    plan = read(out / "plan.json")
    check(
        plan == [{"task": p.key, "prefix": digest(p.prefix), "proposals": options} for p, options in jobs],
        "Proposal mismatch",
    )
    rows = read(out / "summary.json")
    check(len(rows) == len(jobs), "Missing receipts")
    for (p, options), row in zip(jobs, rows, strict=True):
        check(p.key == row["task"] and p.name == row["name"], "Wrong subject")
        proof = []
        queue = list(options)
        for cert in row["certificates"]:
            check(not proof and queue and cert["proposal"] == queue.pop(0), "Unreported proposal or order")
            trace = [cert["proposal"]["tactic"]]
            src = source_for(p, trace)
            matched = accept(SimpleNamespace(**cert), src)
            check(matched == cert["matched"], "Bad certificate")
            if matched:
                proof = trace
                check((out / (p.key + ".lean")).read_bytes() == src.encode(), "Mismatched source")
        check((proof or not queue) and row["proof"] == proof, "Incomplete or unsupported proof")
    print("Audited", len(rows), "statements and", sum(bool(r["proof"]) for r in rows), "successful proofs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("folder", "out", "--packets", "--custom"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--audit", action="store_true")
    args = vars(parser.parse_args())
    (audit if args.pop("audit") else run)(**args)
