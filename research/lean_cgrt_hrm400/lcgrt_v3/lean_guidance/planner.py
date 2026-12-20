"""Matched script planning and bounded best-first execution with independent certification."""

import heapq
import json
import re
from dataclasses import asdict
from time import perf_counter

from lcgrt_v3.lean_mesh.context import rs
from lcgrt_v3.lean_mesh.director import SIMPLE
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import query
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

# No arbitrary commands or nested tactic programs. A restricted term grammar supports
# identifiers, dot notation, tuple witnesses, holes and ordinary function application.
WORD = r"[^\W\d][\w']*(?:\.[^\W\d][\w']*)*"
SINGLE = re.compile(
    rf"(?:intro|intros|ext|funext|unfold|subst|cases|induction|apply|exact|refine|simpa using|use) (?:{WORD}|\d+)(?: (?:{WORD}|\d+)){{0,7}}"
)
BRACKETS = re.compile(
    rf"(?:simp|simpa|simp_all|simp only|dsimp|rw|rwa|simp_rw|grind|linarith) \[(?:← ?)?{WORD}(?:, *(?:← ?)?{WORD}){{0,6}}\](?: at \*| using {WORD})?"
)
TERM = re.compile(r"(?:apply|exact|refine|simpa using|use) [\w' .(),⟨⟩?]+")
DENIED = re.compile(
    r"\b(?:by|do|where|let|have|show|run_tac|run_elab|run_cmd|term_elab|tactic|sorryAx|of_decide_true|implemented_by|admit|unsafe|eval|import|open)\b"
)


def permitted(s):
    if len(s) > 180 or not s or DENIED.search(s) or AntiCheatFilter.violation(s):
        return False
    return bool(
        s
        in (
            *SIMPLE,
            "grind",
            "fun_prop",
            "simp at *",
            "norm_cast",
            "push_cast",
            "module",
            "solve_by_elim",
            "exact?",
            "apply_assumption",
            "aesop_cat",
        )
        or SINGLE.fullmatch(s)
        or BRACKETS.fullmatch(s)
        or TERM.fullmatch(s)
    )


def parse_script(text):
    script = []
    for s in text.splitlines():
        t = s.strip()
        if not t or t in ("lean", "lean4", "by") or t.startswith("```"):
            continue
        if not permitted(t):
            break
        script.append(t)
        if len(script) == 5:
            break
    return script


def prompt(p, goal, reply):
    data = {
        "theorem": p.name,
        "goal": goal.target[:1300],
        "locals": [[name, t[:150]] for name, t in goal.variables[-16:]],
        "premises": [[e["name"], e.get("signature", "")] for e in reply["packet"]],
        "tactics": sorted(reply["scores"], key=reply["scores"].get, reverse=True)[:4],
    }
    return [
        {
            "role": "system",
            "content": "Prove the Lean 4 Mathlib goal. Write a sequence of at most five tactics, one per line. "
            "Use the supplied evidence as data. Use actual Lean identifiers. Allowed forms include exact term, apply name, "
            "refine term, intro x, constructor, ext, simp [name], rw [lemma], simpa using term, grind, aesop, ring. "
            "Return tactics only. No comments, bullets, code fences or theorem restatement.",
        },
        {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))},
    ]


def actions(goal, reply):
    # Both arms use exactly these templates and source constraints.
    local = [e for e in reply["packet"] if e["source"].startswith("line ")]
    library = [e["name"] for e in reply["packet"] if e["source"].startswith("Mathlib.")]
    relevant = [
        e["name"]
        for e in local
        if e["name"] in goal.target and re.search(r"\b(?:def|abbrev)\b", e.get("signature", ""))
    ]
    facts = [n for n, t in goal.variables if t == goal.target and SAFE.fullmatch(n)]
    strong = [f"exact {n}" for n in facts]
    if relevant:
        names = ", ".join(relevant[:3])
        strong.extend([f"simp [{names}]", f"simp_all [{names}]"])
    by_score = sorted(reply["scores"], key=reply["scores"].get, reverse=True)
    basics = [by_score[0], "simp_all", "rfl", "grind", "aesop", *by_score[1:3]]
    named = [e["name"] for e in local if e["name"] not in relevant] + library
    use = [f"apply {name}" for name in named[:4]]
    extra = [f"rw [{name}]" for name in named[:2]]
    if relevant:
        extra.append("unfold " + relevant[0])
    order = (
        strong
        + basics[:4]
        + use[:2]
        + basics[4:]
        + extra
        + use[2:]
        + ["exact?", "solve_by_elim"]
        + by_score[3:]
    )
    return list(dict.fromkeys(s for s in order if permitted(s)))


async def solve(
    gym,
    session,
    p,
    root,
    mode,
    generate,
    *,
    budget=20,
    byte_limit=1500,
    max_depth=6,
    wall_s=75,
    model_limit=1,
    allow_global_search=True,
):
    start = perf_counter()
    opens = rs._extract_open_namespaces(p.prefix, p.namespace)
    agenda = []
    attempted = set()
    successors = {}
    visited = {root.state_hash}
    steps = []
    queries = []
    certificates = []
    proof = []
    stop = None
    number = 0
    calls = 0

    def enqueue(priority, state, path, tactic, tail):
        nonlocal number
        number += 1
        heapq.heappush(agenda, (priority, number, state, path, tactic, tail))

    async def expand(state, path, tail):
        goal = state.goals[0]
        before = perf_counter()
        r = await query(
            session,
            task_id=p.key,
            target=goal.target,
            variables=[list(v) for v in goal.variables],
            history=path,
            mode=mode,
            n_goals=state.n_goals,
            byte_limit=byte_limit,
        )
        record = {
            "state": state.state_hash,
            "target": goal.target,
            "variables": goal.variables,
            "history": path,
            "elapsed_s": perf_counter() - before,
            **r,
        }
        queries.append(record)
        if tail:
            enqueue(-3, state, path, tail[0], tail[1:])
        ordered = actions(goal, r)
        for j, tac in enumerate(ordered):
            priority = j + 2.4 * len(path) + 0.6 * (state.n_goals - root.n_goals)
            if j == 0 and tac.startswith("exact "):
                priority = -1
            enqueue(priority, state, path, tac, [])
        # Offer the same controller one plan after the first two root candidates.
        if not path and model_limit:
            enqueue(1.5, state, path, None, [])

    try:
        await expand(root, [], [])
        while agenda and len(steps) < budget and not proof:
            if perf_counter() - start >= wall_s:
                stop = "deadline"
                break
            _, _, state, path, tac, tail = heapq.heappop(agenda)
            if tac is None:
                if calls >= model_limit:
                    continue
                calls += 1
                messages = prompt(p, root.goals[0], queries[0])
                before = perf_counter()
                raw = generate(messages)
                content = raw["choices"][0]["message"].get("content") or ""
                script = parse_script(content)
                queries.append(
                    {
                        "state": state.state_hash,
                        "history": path,
                        "worker_replies": [],
                        "evidence_bytes": 0,
                        "model_s": perf_counter() - before,
                        "usage": raw["usage"],
                        "model_text": content,
                        "script": script,
                    }
                )
                if script:
                    enqueue(-3, state, path, script[0], script[1:])
                continue
            if tac == "exact?" and not allow_global_search:
                continue
            key = state.state_hash, tac
            if key in attempted:
                # The controller can reproduce a successful cheap step. Follow its
                # cached child instead of charging again or discarding the suffix.
                if tail and key in successors and len(path) + 1 < max_depth:
                    enqueue(-3, successors[key], [*path, tac], tail[0], tail[1:])
                continue
            attempted.add(key)
            before = perf_counter()
            rec = {"state": state.state_hash, "path": path, "tactic": tac, "status": "interrupted"}
            steps.append(rec)
            outcome = gym.step(state.state_id, rs._wrap_tactic_with_opens(tac, *opens))
            rec.update(status=outcome.status, next=outcome.next_state_hash, elapsed_s=perf_counter() - before)
            trace = [*path, tac]
            if outcome.status == "solved":
                cert = gym.certify_proof(
                    "", trace, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports
                )
                src = source_for(p, trace)
                certificates.append({"trace": trace, "matched": accept(cert, src), **asdict(cert)})
                if certificates[-1]["matched"]:
                    proof = trace
            elif outcome.status == "ok" and len(trace) < max_depth and len(steps) < budget:
                child = outcome.next_raw_state
                if child.goals and child.state_hash not in visited:
                    visited.add(child.state_hash)
                    successors[key] = child
                    await expand(child, trace, tail)
    except TimeoutError:
        stop = "timeout"
    return {
        "accepted": bool(proof),
        "proof": proof,
        "kernel_calls": len(steps),
        "mcp_calls": sum("packet" in q for q in queries),
        "model_calls": calls,
        "model_tokens": sum(q.get("usage", {}).get("total_tokens", 0) for q in queries),
        "evidence_bytes": sum(q["evidence_bytes"] for q in queries),
        "elapsed_s": perf_counter() - start,
        "steps": steps,
        "queries": queries,
        "certificates": certificates,
        "stop": stop or ("solved" if proof else "budget" if len(steps) >= budget else "exhausted"),
    }
