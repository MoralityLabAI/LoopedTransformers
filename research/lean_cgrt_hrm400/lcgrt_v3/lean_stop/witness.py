"""Synthesize a fixed-point witness and check each proof field in a fresh Lean environment."""

import argparse
import asyncio
from collections import Counter
from pathlib import Path

from lcgrt_v3.lean_focus.kernel import Kernel, digest, encode, write
from lcgrt_v3.lean_hybrid.retrieve import rows
from lcgrt_v3.lean_router.ledger import axiom_check
from lcgrt_v3.lean_router.split import read

from .exact import audit, direct
from .service import allowed, client, terms_in

BINDERS = """{α : Type*} [MetricSpace α] [CompleteSpace α] [Nonempty α]
    {K : NNReal} (f : α → α) (hf : ContractingWith K f)"""
FIELDS = [
    "Function.IsFixedPt f w",
    "(∀ x, Function.IsFixedPt f x → x = w)",
    "(∀ x, Filter.Tendsto (fun n : ℕ => f^[n] x) Filter.atTop (nhds w))",
    "(∀ x, dist x w ≤ dist x (f x) / (1 - (K : ℝ)))",
]
PREDICATE = "ContractingWith"
ARGS = ["f", "hf"]
JOIN = " ∧\n      "
TARGET = "∃ w, " + JOIN.join(FIELDS)


def verify_packet(reply, query, library):
    if reply["query"] != digest([query, PREDICATE, ARGS]) or not 1 <= len(reply["items"]) <= 12:
        raise ValueError("Unexpected query result")
    vals = reply["anchors"]
    audit(vals, reply["decision"])
    order = sorted(range(len(vals)), key=lambda i: direct(vals[i]), reverse=True)
    if [p["slot"] for p in reply["items"]] != order[:12]:
        raise ValueError("Wrong order")
    for p in reply["items"]:
        name = p["name"]
        if not allowed(name) or not name.startswith(PREDICATE + ".") or name not in library:
            raise ValueError("Unknown name")
        src, sig = library[name]
        if (
            p["heads"] != terms_in(sig, PREDICATE, ARGS)
            or p["source"] != src
            or p["signature"] != digest(sig)
        ):
            raise ValueError("Changed signature")


def apply(name, field):
    if not allowed(name):
        raise ValueError("Unsafe name")
    prefix = "intros; " if field.startswith("(∀") else ""
    suffix = "; assumption" if "→" in field else ""
    return prefix + "apply _root_." + name + suffix


def substitute(text, term):
    import re

    return re.sub(r"\bw\b", "(" + term + ")", text)


def declaration(name, target, body):
    return f"theorem {name} {BINDERS} :\n    {target} := by\n  {body}\n\n#print axioms {name}\n"


def assemble(term, selected):
    if len(selected) != len(FIELDS):
        raise ValueError("Missing field")
    head = term.removeprefix("_root_.").removesuffix(" " + " ".join(ARGS))
    if (
        not allowed(head)
        or not head.startswith(PREDICATE + ".")
        or term != "_root_." + head + " " + " ".join(ARGS)
    ):
        raise ValueError("Unsafe term")
    goals = ", ?_" * len(FIELDS)
    body = (
        "refine ⟨"
        + term
        + goals
        + "⟩"
        + "".join("\n  · " + apply(n, field) for n, field in zip(selected, FIELDS, strict=True))
    )
    return declaration("limitWitness", TARGET, body)


def attempt(kernel, name, text, ledger):
    kernel.proc.stdin.write(encode(text) + "\n")
    kernel.proc.stdin.flush()
    result = kernel.read()
    ok = (
        not result["errors"]
        and not result["targets"]
        and len(result["reports"]) == 1
        and axiom_check("_root_." + name, result["reports"][0]) is not None
    )
    ledger.append(
        {
            "name": name,
            "source": digest(text),
            "errors": result["errors"],
            "reports": result["reports"],
            "ok": ok,
        }
    )
    return ok


async def search(root, verify=False):
    folder = root / "stop"
    lib = {n: (s, t) for n, s, t in rows(root / "printable.jsonl") if n.startswith(PREDICATE + ".")}
    requests = []
    trials = []
    async with client(root) as retrieve:

        async def ask(text):
            q = BINDERS + " : " + text
            reply = await retrieve(goal=q, predicate=PREDICATE, locals_=ARGS)
            verify_packet(reply, q, lib)
            requests.append({"goal": q, "reply": reply})
            return reply["items"]

        hints = await ask(TARGET)
        counts = Counter(h for p in hints for h in p["heads"])
        print("witness heads", counts)
        with Kernel() as kernel:
            for head, count in counts.most_common(3):
                if count < 2:
                    continue
                term = "_root_." + head + " " + " ".join(ARGS)
                selected = []
                for field in FIELDS:
                    target = substitute(field, term)
                    ranked = await ask(target)
                    for rank, p in enumerate(ranked, 1):
                        text = declaration("fieldProbe", target, apply(p["name"], field))
                        if attempt(kernel, "fieldProbe", text, trials):
                            print("field", len(selected) + 1, rank, p["name"])
                            selected.append(p["name"])
                            break
                    else:
                        print("open", target, [p["name"] for p in ranked])
                        break
                if len(selected) == len(FIELDS):
                    proof = assemble(term, selected)
                    if attempt(kernel, "limitWitness", proof, trials):
                        break
            else:
                raise RuntimeError("No checked witness. Last attempt " + str(trials[-1:]))
    data = {"requests": requests, "attempts": trials, "proof": proof}
    if verify:
        if read(folder / "witness.json") != data:
            raise ValueError("Witness replay changed")
    else:
        write(folder / "witness.json", data)
    print(len(requests), "requests", len(trials), "Lean calls")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", action="store_true")
    asyncio.run(search(**vars(ap.parse_args())))
