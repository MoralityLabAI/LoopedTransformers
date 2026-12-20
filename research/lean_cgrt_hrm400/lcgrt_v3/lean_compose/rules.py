"""Small constructive workers. Proposals are hypotheses until checked by Lean.

These match a restricted surface syntax, never the target's file, key, or name.
They deliberately abstain for unsupported shapes. Use only on trusted Lean contexts.
"""

import re
from dataclasses import dataclass

from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_router.actions import LOCAL, context
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

V = r"[A-Za-z_][A-Za-z_0-9']*"
D = V + r"(?:\." + V + r")*"
PARAM = re.compile(rf"\(({V}(?: {V})*) : ((?:[^():]|\([^()]*\))+)\)")


@dataclass(frozen=True)
class Plan:
    worker: str
    proof: tuple[str, ...]
    premises: tuple[str, ...] = ()


def flat(s):
    return " ".join(s.split())


def split_goal(header):
    """Only accept the top-level colon of a simple theorem binder list."""
    stmt = flat(header)
    if not stmt.endswith(":= by"):
        return "", ""
    depth = 0
    for i, c in enumerate(stmt):
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        elif c == ":" and not depth and stmt[i : i + 2] != ":=":
            return stmt[:i].strip(), stmt[i + 1 : -5].strip()
        if depth < 0:
            break
    return "", ""


def local_facts(ctx, name):
    """Names and first statement lines, excluding the theorem being constructed."""
    return {
        n: flat(body.partition(":=")[0])
        for kind, n, body in LOCAL.findall(ctx)
        if kind in {"theorem", "lemma"} and SAFE.fullmatch(n) and n != name
    }


def external(goal, params, packet, ctx):
    for row in packet:
        name, typ = row["name"], row.get("signature", "")
        if not SAFE.fullmatch(name) or not typ:
            continue
        ex = re.fullmatch(rf"∃ {V}, .+ = ({V})", goal)
        if (
            ex
            and ", Function.Surjective " in typ
            and ex[1] in params
            and "→" not in typ.split(", Function.Surjective ")[-1]
        ):
            # For a wrapped quotient type Lean may need an explicit ideal.
            fn = re.match(rf"∃ {V}, ({D}) ", goal)
            if fn and name == "Ideal.Quotient.mk_surjective":
                for kind, local, body in LOCAL.findall(ctx):
                    if kind != "def" or local != fn[1]:
                        continue
                    arg = re.search(rf"Ideal\.Quotient\.mk (\({D}(?: {V})+\)|{V}) ", body)
                    if arg:
                        if "WithAbs.toAbs" in body:
                            yield Plan(
                                "unwrap",
                                (
                                    f"obtain ⟨u, hu⟩ := {name} (I := {arg[1]}) (WithAbs.ofAbs {ex[1]})",
                                    "refine ⟨u, ?_⟩",
                                    f"unfold {local}",
                                    "rw [hu] <;> rfl",
                                ),
                                (name, local),
                            )
                        else:
                            yield Plan(
                                "preimage_at", (f"exact {name} (I := {arg[1]}) {ex[1]}",), (name, local)
                            )
            yield Plan("preimage", (f"exact {name} {ex[1]}",), (name,))
        diff = re.fullmatch(rf"‖({V}) - ({V})‖ ≤ max ‖\1‖ ‖\2‖", goal)
        if diff and re.search(r"‖\w+ \+ \w+‖ ≤ max ‖\w+‖ ‖\w+‖$", typ):
            yield Plan(
                "negate",
                (f"simpa only [sub_eq_add_neg, norm_neg] using {name} {diff[1]} (-{diff[2]})",),
                (name,),
            )
        if "‖∑' " in goal and "‖∑' " in typ and "→ ‖∑' " in typ and " ≤ " in goal:
            for h, t in params.items():
                if t.startswith("∀ ") and "‖" in t and " ≤ " in t:
                    yield Plan("specialize", (f"exact {name} {h}",), (name,))


def algebra(goal, binders, params, ctx, facts, defs):
    # Derive closure under subtraction from closure under addition and negation.
    diff = re.fullmatch(rf"({D}) \(({V}) - ({V})\)", goal)
    if diff:
        pred, a, b = diff.groups()
        args = {t: h for h, t in params.items()}
        x, y = args.get(f"{pred} {a}"), args.get(f"{pred} {b}")
        for add in facts:
            stem = add.removesuffix("_add")
            neg = stem + "_neg"
            if (
                x
                and y
                and add.endswith("_add")
                and neg in facts
                and pred in facts[add]
                and pred in facts[neg]
            ):
                yield Plan("subtraction", ("rw [sub_eq_add_neg]", f"exact {add} {x} ({neg} {y})"), (add, neg))

    # Transport nonvanishing along a local relation preserving norm.
    nz = re.fullmatch(rf"({V}) ≠ 0", goal)
    if nz:
        for h, t in params.items():
            rel = re.fullmatch(rf"({D}) ({V}) {re.escape(nz[1])}", t)
            if not rel:
                continue
            lemma = rel[1] + ".norm_eq"
            if lemma in facts:
                for hx, tx in params.items():
                    if tx == rel[2] + " ≠ 0":
                        yield Plan(
                            "nonzero",
                            (
                                "intro hz",
                                f"have he := {h}.norm_eq",
                                "rw [hz, norm_zero] at he",
                                f"exact {hx} (norm_eq_zero.mp he.symm)",
                            ),
                            (lemma,),
                        )

    # Multiplicativity plus preservation of one entails preservation of powers.
    power = re.fullmatch(rf"({V}) \(({V}) \^ ({V})\) = \1 \2 \^ \3", goal)
    if power:
        f, _, n = power.groups()
        for hw, t in params.items():
            rel = re.fullmatch(rf"({D}) {re.escape(f)}", t)
            if not rel or not re.search(rf"^structure {re.escape(rel[1])}\b", ctx, re.MULTILINE):
                continue
            for one, premise in params.items():
                if premise == f + " 1 = 1" and params.get(n) in {"ℕ", "Nat"}:
                    yield Plan(
                        "induction",
                        (
                            f"induction {n} with",
                            f"| zero => simp [{one}]",
                            f"| succ k ih => rw [pow_succ, pow_succ, {hw}.mul, ih]",
                        ),
                        (rel[1] + ".mul",),
                    )

    # Successor of an iterated power with a truncated natural offset.
    step = re.fullmatch(rf"({D}) (.*?)\(({V}) \+ 1\) (.*?) = \1 \2\3 \4 \^ ({V})", goal)
    if step and step[1] in defs:
        fn, _, n, _, _ = step.groups()
        for typ in params.values():
            lower = re.fullmatch(rf"({V}(?:\.[12])?) ≤ {re.escape(n)}", typ)
            if lower:
                k = lower[1]
                yield Plan(
                    "succ",
                    (f"unfold {fn}", f"rw [show {n} + 1 - {k} = {n} - {k} + 1 by omega, pow_succ, pow_mul]"),
                    (fn,),
                )

    # The exponent is the value of an index in a singleton finite type.
    prod = re.fullmatch(rf"({D}) (?:{V} )+({V}) = 1", goal)
    if (
        prod
        and prod[1] in defs
        and re.search(rf"\({re.escape(prod[2])} : [^:]*→ Fin \({V} \^ 0\)\)", binders)
    ):
        fn, k = prod.groups()
        yield Plan(
            "singleton",
            (
                f"unfold {fn}",
                "apply Finset.prod_eq_one",
                "intro i _",
                f"have hi := ({k} i).isLt",
                "simp only [pow_zero] at hi",
                f"rw [show ({k} i).val = 0 by omega, pow_zero]",
            ),
            (fn,),
        )

    # Reduce invariance of norm to invariance of minimal polynomial under equivalence.
    inv = re.fullmatch(rf"‖({V}) ({V})‖ = ‖\2‖", goal)
    if inv and "≃ₐ" in params.get(inv[1], ""):
        g, x = inv.groups()
        for hx, t in params.items():
            if t.startswith("IsIntegral ") and t.endswith(" " + x):
                for name in facts:
                    if name.endswith("norm_eq_of_minpoly_eq"):
                        yield Plan(
                            "invariant",
                            ("symm", f"apply {name} {hx}", f"exact (minpoly.algEquiv_eq {g} {x}).symm"),
                            (name, "minpoly.algEquiv_eq"),
                        )

    # Equality for a chosen representative follows from congruence on quotient fibers.
    rep = re.fullmatch(rf"({D}) ((?:{V} )*)\(Ideal.Quotient.mk .+\) = ({D}) \2({V})", goal)
    if rep and rep[1] in defs:
        for name in facts:
            if name.startswith(rep[3] + "_eq_of_sub_mem_"):
                yield Plan(
                    "representative",
                    (
                        f"unfold {rep[1]}",
                        f"apply {name}",
                        "apply Ideal.Quotient.eq.mp",
                        "exact (Ideal.Quotient.mk_surjective _).choose_spec",
                    ),
                    (rep[1], name, "Ideal.Quotient.eq", "Ideal.Quotient.mk_surjective"),
                )


def structural(goal, params, defs):
    inj = re.match(rf"Function.Injective \(({D}) ", goal)
    if inj and inj[1] in defs:
        fn = inj[1]
        yield Plan("pair", ("rintro ⟨a, b⟩ ⟨c, d⟩ he", f"simp [{fn}] at he", "simp [he]"), (fn,))
        yield Plan("pair_ext", ("intro x y he", f"simp [{fn}] at he", "exact Prod.ext he.2 he.1"), (fn,))
        yield Plan(
            "pointwise",
            ("intro x y he", "ext i", "have hi := congrArg (fun f => f i) he", f"simpa [{fn}] using hi"),
            (fn,),
        )
    rank = re.fullmatch(rf"({V})\.IsRkFinite ({V})", goal)
    if rank:
        n, target = rank.groups()
        for h, t in params.items():
            if t.startswith(f"{n}.closure {target} = {n}.closure "):
                for hyp, typ in params.items():
                    if typ == f"{n}.IsRkFinite " + t.split()[-1]:
                        yield Plan(
                            "closure",
                            (f"have hc := {hyp}.closure", f"rw [← {h}] at hc", "simpa using hc"),
                            ("Matroid.IsRkFinite.closure",),
                        )
                        for bridge in ("Matroid.isRkFinite_iff", "← Matroid.eRk_lt_top_iff"):
                            yield Plan(
                                "finite_rank",
                                (
                                    f"rw [{bridge}] at {hyp} ⊢",
                                    f"rw [← {n}.eRk_closure_eq, {h}, {n}.eRk_closure_eq]",
                                    f"exact {hyp}",
                                ),
                                (bridge.removeprefix("← "), "Matroid.eRk_closure_eq"),
                            )
    if re.fullmatch(rf"IsUltrametricDist \(UniformSpace\.Completion {V}\)", goal):
        yield Plan(
            "dense",
            (
                "constructor",
                "intro x y z",
                "induction x, y, z using UniformSpace.Completion.induction_on₃",
                "· apply isClosed_le <;> fun_prop",
                "· rename_i a b c",
                "  simpa only [UniformSpace.Completion.dist_eq] using dist_triangle_max a b c",
            ),
            ("UniformSpace.Completion.induction_on₃", "UniformSpace.Completion.dist_eq", "dist_triangle_max"),
        )
    if goal.startswith("Is") and re.fullmatch(rf"{D} \({D} {V}\)", goal):
        yield Plan("instance", ("infer_instance",))
    summed = re.fullmatch(rf"\(∑ ({V}) ∈ ({V}), ({V}) \1\)\.totalDegree ≤ ({V})", goal)
    if summed:
        _, s, g, _ = summed.groups()
        for h, t in params.items():
            if t.startswith("∀ ") and "totalDegree" in t:
                yield Plan(
                    "sum_bound",
                    (
                        "classical",
                        f"induction {s} using Finset.induction_on with",
                        "| empty => simp",
                        "| @insert a s ha ih =>",
                        "  rw [Finset.sum_insert ha]",
                        f"  refine le_trans (b := max ({g} a).totalDegree (∑ x ∈ s, {g} x).totalDegree) ?_ ?_",
                        "  · apply MvPolynomial.totalDegree_add",
                        f"  · exact max_le ({h} a (by simp)) (ih fun i hi => {h} i (by simp [hi]))",
                    ),
                    ("MvPolynomial.totalDegree_add",),
                )


def propose(p, packet, limit=3):
    if not 1 <= limit <= 3:
        raise ValueError("Expected one to three proposals")
    binders, goal = split_goal(p.header)
    ctx = context(p)
    facts = local_facts(ctx, p.name)
    defs = {n for k, n, _ in LOCAL.findall(ctx) if k in {"def", "abbrev"} and n != p.name}
    params = {n: t for group, t in PARAM.findall(binders) for n in group.split()}
    options = [
        *external(goal, params, packet, ctx),
        *algebra(goal, binders, params, ctx, facts, defs),
        *structural(goal, params, defs),
    ]
    result = []
    for plan in options:
        script = "\n".join(plan.proof)
        if (
            len(script) <= 500
            and p.name not in plan.premises
            and not AntiCheatFilter.violation(script)
            and all(plan.proof != earlier.proof for earlier in result)
        ):
            result.append(plan)
    return result[:limit]
