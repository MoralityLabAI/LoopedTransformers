from itertools import product

from .curriculum import boolean_structure, canonical, circuit_mask, circuit_recursive
from .run import BATCH, UPDATES, freeze_credit
from .training import balanced, schedule


def test_boolean_target_order_survives_private_bundle_serialization():
    import json

    cert = {"corrupted": {"A": 0, "B": 0},
            "gates": [["Z2", "A", "XOR", "B"], ["Z9", "A", "NAND", "B"],
                      ["Z11", "A", "AND", "A"]],
            "targets": {"Z2": 1, "Z9": 1, "Z11": 0}}
    roundtrip = json.loads(canonical(cert))
    for candidate in [cert, roundtrip]:
        assert [circuit_recursive(candidate, k) for k in [1, 2, 3]] == [3, 3, 2]
        assert [circuit_mask(candidate, k) for k in [1, 2, 3]] == [3, 3, 2]
    renamed = {"corrupted": {"A": 0, "B": 0}, "gates": [[z, "B" if a == "A" else "A", op,
                                                           "B" if b == "A" else "A"]
                                                          for z, a, op, b in cert["gates"]]}
    assert boolean_structure(cert) == boolean_structure(renamed)


def test_bounded_weights_match_mass_and_shuffle_distribution():
    for a, b in product((-12, -.54, 0, .1, .93, 20), repeat=2):
        weights = balanced(a, b)
        assert sum(weights) == 2
        assert 0.5 <= min(weights) <= max(weights) <= 1.5
        assert weights[::-1] == balanced(b, a)
        assert all(w * 1024 == int(w * 1024) for w in weights)


def test_bank_ignores_exposed_development_targets():
    families = ("pointer", "affine", "boolean", "lean")
    train = [{"root": f"train-{family}", "split": "train", "family": family, "phase": phase,
              "credit": float(phase)} for family in families for phase in (0, 1)]
    exposed = [{**train[0], "split": "calibration", "root": "dev", "credit": -1}]
    assert freeze_credit(train, "base", "train") == freeze_credit(train + exposed, "base", "train")


def test_seeded_batches_repeat_only_across_updates():
    roots = [str(i) for i in range(48)]
    batches = schedule(roots, 42)
    assert len(batches) == UPDATES
    assert all(len(set(batch)) == BATCH for batch in batches)
    assert batches == schedule(roots[::-1], 42)
    assert batches != schedule(roots, 43)
