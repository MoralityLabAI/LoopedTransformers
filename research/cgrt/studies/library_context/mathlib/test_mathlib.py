"""Fast unit checks independent of the separate full Lean replay."""
from copy import deepcopy
import sqlite3
from pathlib import Path
import tempfile
import unittest

from benchmark import audit
from study import (ARMS, METHODS, PIN, digest, first_valid, inputs, order, populate, write,
                   write_rows)


def example():
    q = dict(module="Mathlib.Data.Finset.Card", scope="Mathlib.Data.Finset.Basic",
             caller="test_site", universes=1, position=3, facts=[["Eq"], ["$sort"], ["List"]])
    candidates = [dict(name="b", requires=q["facts"], valid=True, bytes=200),
                  dict(name="a", requires=[["Iff"], ["$sort"], ["List"]], valid=False, bytes=200)]
    return dict(query=q, witness="b", candidates=candidates)


class TestMathlib(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "raw.jsonl"

    def load(self, *rows):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        write_rows(self.raw, rows)
        gold = populate(db, self.raw)
        return db, gold

    def test_scope_witness_and_budget(self):
        for key, value in (("scope", "Mathlib.Data.List.Basic"), ("scope", "Mathlib.Data.Finset.Card")):
            r = example()
            r["query"][key] = value
            with self.assertRaises(ValueError):
                self.load(r)
        for key, value in (("valid", False), ("valid", 1), ("bytes", 3585), ("requires", [])):
            r = example()
            r["candidates"][0][key] = value
            with self.assertRaises(ValueError):
                self.load(r)

    def test_bucket_completeness_and_multiple_winners(self):
        r = example()
        r["query"]["caller"] = "other"
        r["witness"] = r["candidates"][0]["name"] = "c"
        with self.assertRaises(ValueError):
            self.load(example(), r)
        db, _ = self.load(example())
        db.execute("DELETE FROM slots WHERE name='a'")
        with self.assertRaises(ValueError):
            inputs(db, "test_site")
        self.assertEqual(first_valid(["a", "b"], {"a": True, "b": True}), 1)
        for names in (["a"], ["a", "a"], ["b", "c"]):
            with self.assertRaises(ValueError):
                first_valid(names, {"a": True, "b": False})

    def test_model_features_are_blind_to_labels(self):
        from rankers import features
        import torch
        db, _ = self.load(example())
        q, ps = inputs(db, "test_site")
        r = example()
        r["witness"] = "a"
        for c in r["candidates"]:
            c["valid"] = not c["valid"]
        other, _ = self.load(r)
        q2, ps2 = inputs(other, "test_site")
        self.assertEqual((q, ps), (q2, ps2))
        self.assertEqual(order("signature", q, ps), ["b", "a"])
        for arm in ARMS:
            x = features(q, ps, arm)
            y = features(q2, ps2, arm)
            self.assertTrue(all(torch.equal(x[k], y[k]) for k in x))

    def test_mixed_arity_padding_and_backprop(self):
        import torch
        from rankers import collate, features, new_model
        torch.set_num_threads(1)
        db, _ = self.load(example())
        q, ps = inputs(db, "test_site")
        longer = deepcopy(ps[:1])
        longer[0]["obligations"].append((3, ["Nat"]))
        for arm in ARMS:
            a, b = features(q, ps, arm), features(q, longer, arm)
            model = new_model(arm)
            mixed = model(collate([a, b]))
            torch.testing.assert_close(mixed[0], model(collate([a]))[0], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(mixed[1, :1], model(collate([b]))[0], atol=1e-5, rtol=1e-4)
            mixed[1, 0].backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for p in model.parameters()))

    def test_audit_rejects_wrong_packet_and_missing_replay(self):
        r = example()
        write_rows(self.raw, [r])
        write(self.root / "summary.json", dict(revision=PIN, receipts_sha256=digest(self.raw), dev=1,
              metrics={m: dict(checks=1, top1=1) for m in METHODS}))
        d = dict(caller="test_site", source=r["query"]["module"], scope=r["query"]["scope"],
                 orders={m: ["b", "a"] for m in METHODS}, ranks={m: 1 for m in METHODS})
        write_rows(self.root / "dev.jsonl", [d])
        packet = dict(name="b", query=r["query"], requires=r["query"]["facts"])
        row = dict(caller="test_site", results=[dict(arm=i, checks=1, check_ns=2, packet=packet)
                                               for i in range(4)])
        replay = self.root / "replay.jsonl"
        write_rows(replay, [row])
        self.assertEqual(audit(self.raw, self.root)["ldt"]["first"], 1)
        packet["name"] = "a"
        for rows in ([row], []):
            write_rows(replay, rows)
            with self.assertRaises(ValueError):
                audit(self.raw, self.root)


if __name__ == "__main__":
    unittest.main()
