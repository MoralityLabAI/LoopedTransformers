"""Registered finite gates and seed-macro ablation tables from exported measurements."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .fixtures import registration


def select(rows, **where):
    return [r for r in rows if all(r[k] == v for k, v in where.items())]


def average(rows, k):
    values = [r[k] for r in rows if r[k] is not None]
    return mean(values) if values else None


def summary(rows, k):
    by_seed = [average(select(rows, seed=s), k) for s in sorted({r["seed"] for r in rows})]
    values = [x for x in by_seed if x is not None]
    return f"{mean(values):.3f} ± {stdev(values):.3f}" if len(values) >= 2 else "—"


def render(path):
    def read(name):
        return json.loads((path / f"{name}.json").read_bytes())

    spec = registration()
    a = select(read("migration"), source_loop=1, target_loop=2)
    b, c = read("causal"), read("learning")
    a0 = select(a, method="pca")
    primary = select(b, route="independent")
    lifts = {k: average(select(primary, control="pca"), "donor_exact") -
             average(select(primary, control=k), "donor_exact") for k in ("shuffled", "rotation", "untouched")}
    arms = {arm: select(c, arm=arm) for arm in spec["arms"]}
    sep, anna = arms["anna_separation"], arms["anna"]
    rare_gain = average(anna, "rare_failure_rate") - average(sep, "rare_failure_rate")
    comp_diff = average(sep, "composition_accuracy") - average(anna, "composition_accuracy")
    passed_p = sum(r["p_max"] <= spec["alpha"] for r in a0)
    gates = dict(
        akc01=average(a0, "recall10") >= 10/64+spec["retrieval_delta"] and passed_p == len(a0),
        akc02=min(lifts.values()) >= spec["causal_delta"],
        akc03=rare_gain >= spec["rare_delta"] and comp_diff >= 0 and not any(r["collapsed"] for r in sep),
        recall10=average(a0, "recall10"), cka_passing_groups=passed_p, pca_donor_advantage=lifts,
        rare_failure_reduction=rare_gain, composition_difference=comp_diff)
    lines = ["# Five-seed ablations", "", "Entries show means ± sample SD across model seeds. Each seed weights eligible families equally. Empty denominators are excluded. Retrieval uses 64 candidates per family.", "",
             "## Embedding migration at loops 1→2", "",
             "| Map | Recall@10 | MRR | nDCG | Neighbor overlap | CKA above null mean |",
             "|---|---:|---:|---:|---:|---:|"]
    for m in spec["methods"]:
        lines.append("| " + " | ".join([m] + [summary(select(a, method=m), k) for k in
                     ("recall10", "mrr", "ndcg", "overlap", "calibrated_cka")]) + " |")
    lines += ["", "## Exact donor success on discordant pairs", "",
              "| Intervention | Same model, different loop | Earlier checkpoint | Independent model |",
              "|---|---:|---:|---:|"]
    for ctrl in ("pca", "scaled", "shuffled", "rotation", "donor_self", "self_swap", "untouched"):
        lines.append("| " + " | ".join([ctrl] + [summary(select(b, route=r, control=ctrl), "donor_exact")
                     for r in ("iteration", "checkpoint", "independent")]) + " |")
    lines += ["", "## Independent-model transport by fixture", "",
              "| Family | Discordant pairs per seed | PCA | Shuffled | Donor self |",
              "|---|---:|---:|---:|---:|"]
    for family in spec["families"]:
        rows = select(primary, family=family)
        lines.append("| " + " | ".join([family, str(rows[0]["n"])] + [summary(select(rows, control=k), "donor_exact")
                     for k in ("pca", "shuffled", "donor_self")]) + " |")
    lines += ["", "## Structured training", "",
              "| Arm | Composition exact | Effective rank | Keep on invariant | Twin exact on changed | Rare pair failure | Reached 80% / 20 | Steps among hits | Collapse count |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, rows in arms.items():
        hits = [r["steps_to_generalization"] for r in rows if r["steps_to_generalization"] is not None]
        lines.append("| " + " | ".join([arm] + [summary(rows, k) for k in ("composition_accuracy", "effective_rank",
                     "locality_keep", "locality_twin_success", "rare_failure_rate")]
                     + [f"{len(hits)} / {len(rows)}", f"{mean(hits):.1f}" if hits else "—",
                        str(sum(r["collapsed"] for r in rows))]) + " |")
    lines += ["", "Rare changed-label pairs per seed on retrieval were " + ", ".join(
        f"{family} {select(anna, family=family)[0]['rare_n']}" for family in spec["families"]) + ".",
              "The archive retains the validation curves, every layer pair and control, and the individual oracle predictions.", ""]
    return gates, "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    gates, tables = render(args.path)
    (args.path / "ablations.md").write_text(tables, encoding="utf-8")
    (args.path / "gates.json").write_text(json.dumps(gates, indent=2)+"\n")
