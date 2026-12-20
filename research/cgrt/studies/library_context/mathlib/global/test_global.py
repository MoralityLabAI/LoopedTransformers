"""Tests for module-blind selection, exact listwise loss, and replay auditing."""
from pathlib import Path
import sqlite3
import tempfile
import unittest

import torch
from audit import check_packet, keyed
from index import DDL, agreement, build_sites, digest_order, encode, instantiate, ordered, vector
from rank import listwise, pattern, new_model, collate


def site():
    return dict(caller="source", source="Mathlib.Data.List.Basic", position=5,
                args=[["Nat"]], facts=[["Eq", "Nat"], ["$sort"]], universes=0,
                label="z-target")


class TestGlobal(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(DDL)
        slots = [["Eq", "@0"], ["$sort"]]
        self.db.executemany("INSERT INTO cards VALUES(?,?,?,?,?)", [
            (0, 1, name, module, encode(slots)) for name, module in
            [("source", "Mathlib.Data.List.Basic"), ("a", "Mathlib.Order.Basic"),
             ("b", "Mathlib.Data.Fintype.Card"), ("z-target", "Mathlib.Data.List.Dedup")]])
        self.db.execute("INSERT INTO cards VALUES(1,1,'u','Mathlib.Order.Basic','[]')")
        self.db.execute("INSERT INTO cards VALUES(0,3,'n','Mathlib.Order.Basic','[]')")

    def test_no_scope_or_witness_filter(self):
        q = site()
        build_sites(self.db, [q])
        n, names, masks = vector(self.db, 0)
        self.assertEqual((n, names, list(masks)), (1, ["a", "b", "z-target"], [3]*3))
        self.db.execute("DELETE FROM sites")
        q.update(label="absent", scope="Mathlib.Unrelated", source="Mathlib.Data.Finset.Card")
        build_sites(self.db, [q])
        self.assertEqual(vector(self.db, 0), (n, names, masks))
        public = self.db.execute("SELECT query FROM sites").fetchone()[0]
        for private in ("label", "scope", "source", "caller", "position"):
            self.assertNotIn(private, public)

    def test_missing_candidate_rejected(self):
        build_sites(self.db, [site()])
        self.db.execute("DELETE FROM cards WHERE name='a'")
        with self.assertRaises(ValueError):
            vector(self.db, 0)

    def test_slot_instantiation(self):
        self.assertEqual(instantiate(["@0", "@1"], [["List", "Nat"], ["Bool"]]),
                         ["List", "Nat", "Bool"])
        self.assertEqual(agreement(site(), [["Eq", "@0"], ["$sort"]]), 3)
        self.assertEqual(agreement(site(), [["Iff"], ["$sort"]]), 2)

    def test_stable_order_and_digest(self):
        names = ["c", "a", "b"]
        masks = [1, 1, 3]
        scores = [0, 1, 1, 2]
        order = ordered(names, masks, scores)
        self.assertEqual(order, [2, 1, 0])
        self.assertEqual(order, ordered(names, masks, scores, reverse=True))
        self.assertNotEqual(digest_order(names, order), digest_order(names, order[::-1]))

    def test_compressed_loss_and_gradient(self):
        x = torch.tensor([0.3, 1.2, -0.7], requires_grad=True)
        counts = torch.tensor([[2, 1, 3], [0, 2, 4]])
        reduced = listwise(x, counts.float().log(), torch.tensor([1, 2]))
        full = torch.stack([torch.logsumexp(x.repeat_interleave(c), 0) - x[i]
                            for c, i in zip(counts, (1, 2))]).mean()
        torch.testing.assert_close(reduced, full)
        torch.testing.assert_close(torch.autograd.grad(reduced, x)[0], torch.autograd.grad(full, x)[0])

    def test_pattern_batching(self):
        torch.set_num_threads(1)
        for arm in ("ldt", "scaffold"):
            model = new_model(arm).eval()
            rows = [pattern(4, k, arm) for k in (1, 7, 31)]
            one = model(collate(rows))[1]
            torch.testing.assert_close(one, model(collate(rows[1:2]))[0], atol=1e-5, rtol=1e-4)

    def test_wrong_query_and_rank(self):
        q = site()
        build_sites(self.db, [q])
        _, names, _ = vector(self.db, 0)
        query = {k: q[k] for k in ("args", "facts", "universes")}
        packet = dict(query=query, name="a", requires=q["facts"])
        result = dict(checks=1, packet=packet)
        check_packet(self.db, q, names, [0], result)
        for bad in (dict(result, checks=2), dict(result, packet=dict(packet, name="b")),
                    dict(result, packet=dict(packet, query=dict(query, scope="x")))):
            with self.assertRaises(ValueError):
                check_packet(self.db, q, names, [0], bad)

    def test_duplicate_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"raw"
            p.write_text('{"caller":"a"}\n'*2)
            with self.assertRaises(ValueError):
                keyed(p, "caller")


if __name__ == "__main__":
    unittest.main()
