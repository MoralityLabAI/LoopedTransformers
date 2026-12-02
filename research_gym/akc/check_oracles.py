"""Cross-check both sides of each Boolean and boundary fixture against upstream verifiers.

Add DataGoblin's src tree and the LBF-20N oracle directory to PYTHONPATH.
"""
import json

from .fixtures import oracle, registration, split_worlds


def crosscheck():
    from datagoblin.cairn_mesh_bench import verify_extended_task
    from lbf20n_oracle import dfs_support_oracle

    worlds = split_worlds(registration())
    counts = {}
    for family in ("boolean_repair", "boundary_factor"):
        count = 0
        for rows in worlds[family].values():
            for w in rows:
                for p in (w.problem, w.twin):
                    answer = oracle(family, p)
                    if family == "boolean_repair":
                        root = p["start"] | p["parity"] << 6 | p["clause"] << 7 | p["forbidden"] << 10
                        ok = verify_extended_task(f"boolean_repair:{root}", answer)
                    else:
                        support = dfs_support_oracle(4, p["domains"], p["edges"], {p["node"]: 1 << p["value"]})
                        ok = answer == support[p["readout"]]
                    if not ok:
                        raise ValueError(f"{family}: upstream disagreement at {w.root}")
                    count += 1
        counts[family] = count
    return counts


if __name__ == "__main__":
    print(json.dumps(crosscheck(), sort_keys=True))
