"""Emit the least-size theorem from a fresh search, with optional local model guidance."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .emit import Compiler
from .regions import compatible, maximum, saturate


def exact(plan):
    top, proof, _ = saturate(plan)
    return [top[i] for i in maximum(compatible(top))], proof


async def guided(args, log):
    from lcgrt_v3.lean_mesh.director import local_model

    from .planner import parse, prompt
    from .replay import verify_order
    from .service import client, validate

    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        async with client(args.workers) as ask:
            packet = await ask("identities")
            verify_order(args.workers, packet, tmp)
            log["order_nodes"] = packet["nodes"]
            plan = args.plan
            if args.model:
                mode = "expert" if args.context else "basic"
                data = await ask("context") if args.context else {}
                messages = prompt(mode, "AB", data)
                with local_model(args.server, args.model, tmp / "local.log") as generate:
                    response = generate(messages)
                raw = response["choices"][0]["message"]["content"]
                plan = parse(raw, "AB")
                log["planner"] = {"messages": messages, "reply": raw, "usage": response["usage"]}
            if plan is None:
                log["attempts"].append({"method": "invalid response", "count": 0})
                return [], {}
            row = await ask("witnesses", schedule=plan, policy="loop")
            selected, proof = validate(plan, "loop", row)
            log["attempts"].append({"method": "loop", "plan": plan, "count": len(selected), "packet": row})
            return selected, proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="Fresh output directory")
    p.add_argument("--workers", type=Path, help="Directory containing the two trained weights")
    p.add_argument("--plan", choices=("AA", "AB", "BA", "BB"), default="AA")
    p.add_argument("--server", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--context", action="store_true")
    args = p.parse_args()
    if (
        bool(args.server) != bool(args.model)
        or (args.model and not args.workers)
        or (args.context and not args.model)
    ):
        p.error("Use --server and --model together with --workers. Context requires the model.")
    if args.output.exists():
        p.error("Choose an unused output directory")
    start = perf_counter()
    log = {"attempts": []}
    if args.workers:
        selected, proof = asyncio.run(guided(args, log))
    else:
        selected, proof = exact(args.plan)
        log["attempts"].append({"method": "exact", "plan": args.plan, "count": len(selected)})
    if len(selected) != 18:
        selected, proof = exact("AA")
        log["attempts"].append({"method": "exact fallback", "plan": "AA", "count": len(selected)})
    c = Compiler(proof)
    text = (
        c.render(selected).rstrip()
        + "\n\n"
        + Path(__file__).with_name("Least.lean.in").read_text(encoding="utf8")
    )
    log.update(seconds=perf_counter() - start, order_lemmas=len(c.edges), point_lemmas=len(c.points))
    args.output.mkdir(parents=True)
    (args.output / "LeanMinimum.lean").write_bytes(text.encode())
    (args.output / "search.json").write_text(json.dumps(log, indent=2), encoding="utf8")
    print([(t["method"], t["count"]) for t in log["attempts"]])
    print("Generated source. Check the file with Lake before relying on this run.")


if __name__ == "__main__":
    main()
