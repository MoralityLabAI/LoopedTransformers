"""Exact finite enumeration. Every bit search is explicitly retrospective."""
from itertools import combinations
from collections import defaultdict
import re

from replay import IDS, TOKEN
from study import OUT, write


def observations(goal):
    # Pure syntax, no target name, reference or per-task identity.
    target = goal.rsplit(" : ", 1)[-1]
    kind = next((op for op in ["↔", "≤", "≥", "<", ">", "="] if op in target), "other")
    bits = {"abs": "|" in target, "add": "+" in target, "mul": "*" in target,
            "pow": "^" in target, "one": "1" in target, "zero": "0" in target,
            "sum": "∑" in target, "derivative": "derivative" in target.lower(),
            "local_proof": bool(re.search(r"\(h\w*\s*:", goal)),
            "function": "→" in goal, "instance": "[" in goal,
            "many_ids": len(set(TOKEN.findall(target))) > 5}
    return kind, bits


def success(row):
    attempts = row["attempts"]
    if set(attempts) != set(IDS) or any(r["status"] not in {"reject", "certified"}
                                        for r in attempts.values()):
        return None
    return frozenset(k for k, a in attempts.items() if a["status"] == "certified")


def search(rows):
    active = {i: success(r) for i, r in rows.items() if success(r)}
    obs = {i: observations(rows[i]["goal"]) for i in active}
    pairs = [(i,j) for i,j in combinations(sorted(active), 2)
             if obs[i][0] == obs[j][0] and active[i].isdisjoint(active[j])]
    pairs.sort(key=lambda pair: (sum(len(TOKEN.findall(rows[x]["goal"])) for x in pair), pair))
    features = sorted(next(iter(obs.values()))[1]) if obs else []

    def groups(bits):
        bins = defaultdict(list)
        for i, (kind, vals) in obs.items():
            bins[(kind, *(int(vals[f]) for f in bits))].append(i)
        return list(bins.values())

    def policy(bits):
        hits = []
        for ids in groups(bits):
            best = max(IDS, key=lambda a: sum(a in active[i] for i in ids))
            hits.extend(i for i in ids if best in active[i])
        return sorted(hits)

    tried = []
    solution = None
    if active:
        for n in range(len(features)+1):
            choices = []
            for bits in combinations(features, n):
                # Common intersection is stronger than pairwise overlap.
                if all(frozenset.intersection(*(active[i] for i in group)) for group in groups(bits)):
                    choices.append(bits)
            tried.append(dict(bits=n, tested=len(list(combinations(features,n))), viable=len(choices)))
            if choices:
                solution = choices[0]
                break
    ws = []
    for i,j in pairs:
        sep = [f for f in features if obs[i][1][f]!=obs[j][1][f]]
        ws.append(dict(left=i, right=j, phi=obs[i][0], separating_bits=sep,
                       left_value=obs[i][1][sep[0]] if sep else None))
    result = dict(incomplete=sorted(i for i,r in rows.items() if success(r) is None),
                  empty=sorted(i for i,r in rows.items() if success(r)==frozenset()),
                  successful={i:sorted(a) for i,a in active.items()}, witnesses=ws,
                  feature_search=tried, minimum_in_dictionary=solution,
                  optimal_coarse_in_sample=policy(()),
                  optimal_refined_in_sample=policy(solution) if solution is not None else None)
    if pairs and ws[0]["separating_bits"]:
        # Fixed decoder on the smallest pair. Mask vs restore vs swap the bit
        # while leaving its two actions unchanged. No deployment or retraining.
        i,j = pairs[0]
        bit = ws[0]["separating_bits"][0]
        mapping = {obs[x][1][bit]: sorted(active[x])[0] for x in (i,j)}
        result["intervention"] = {x:{k:dict(action=mapping[b], solved=mapping[b] in active[x])
            for k,b in [("masked",False),("restore",obs[x][1][bit]),("swap",not obs[x][1][bit])]}
            for x in (i,j)}
    return result


def formal(result):
    lines = ["import Init", "namespace Replay", ""]
    for n,w in enumerate(result["witnesses"]):
        i, j = w["left"], w["right"]
        def pred(k):
            return " ∨ ".join("a = "+str(IDS.index(a)) for a in result["successful"][k])
        lines += [f"-- {i} / {j}", f"def left{n} (a : Fin 6) : Prop := {pred(i)}",
                  f"def right{n} (a : Fin 6) : Prop := {pred(j)}",
                  f"theorem disjoint{n} : ∀ a : Fin 6, ¬ (left{n} a ∧ right{n} a) := by",
                  f"  unfold left{n} right{n}", "  decide",
                  f"theorem feasible{n} : (∃ a, left{n} a) ∧ (∃ b, right{n} b) := by",
                  f"  unfold left{n} right{n}", "  decide",
                  f"theorem blocked{n} (f : Unit → Fin 6) : ¬ (left{n} (f ()) ∧ right{n} (f ())) :=",
                  f"  disjoint{n} (f ())", f"#print axioms disjoint{n}",
                  f"#print axioms feasible{n}", f"#print axioms blocked{n}", ""]
        if w["separating_bits"]:
            a,b = [IDS.index(result["successful"][k][0]) for k in (i,j)]
            la = str(w["left_value"]).lower()
            lb = str(not w["left_value"]).lower()
            lines += [f"-- Bit {w['separating_bits'][0]}, left = {la}, right = {lb}",
                      f"def choose{n} (v : Bool) : Fin 6 := if v = {la} then {a} else {b}",
                      f"theorem restore{n} : left{n} (choose{n} {la}) ∧ right{n} (choose{n} {lb}) ∧",
                      f"    ¬left{n} (choose{n} {lb}) ∧ ¬right{n} (choose{n} {la}) := by",
                      f"  unfold left{n} right{n} choose{n}", "  decide",
                      f"#print axioms restore{n}", ""]
    lines += ["end Replay", ""]
    (OUT/"Replay.lean").write_text("\n".join(lines), encoding="utf8", newline="\n")
