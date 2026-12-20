"""Run from this directory with the pinned Lean on LEAN or PATH."""
import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from library import HERE, eligible, generate, lean_check, lookup, populate, symbolic
from pipeline import retrieve


class TestContext(unittest.TestCase):
    def setUp(self):
        self.q = json.loads((HERE / "query.json").read_text())
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        populate(self.db, [generate(192)])
        self.req = lookup(self.db, self.q, prefilter=True)

    def test_sql_scopes_and_missing_dependency(self):
        self.assertEqual(len(self.req["packets"]), 1)
        for q in [dict(self.q, rev=1), dict(self.q, scope=0), dict(self.q, facts=[])]:
            self.assertEqual(lookup(self.db, q, prefilter=True)["packets"], [])
        self.db.execute("DELETE FROM cards WHERE scope=192 AND id=224")
        self.assertEqual(lookup(self.db, self.q, prefilter=True)["packets"], [])

    def test_reject_mixed_root(self):
        other = generate(193)
        other["cards"][0]["scope"] = 192
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        with self.assertRaises(ValueError):
            populate(db, [other])

    def test_guard_faults_and_bound(self):
        requests = [self.req]

        def fault(path, val):
            data = copy.deepcopy(self.req)
            obj = data["packets"][0]
            *prefix, key = path.split(".")
            for part in prefix:
                obj = obj[part]
            obj[key] = val
            requests.append(data)

        fault("bridge.rev", 1)
        fault("top.scope", 111)
        fault("bridge.scope", 777)
        fault("top.rev", 1)
        fault("needs", 0)
        fault("top.key", 224)
        fault("top.head.strict", False)
        fault("bridge.head.src", 0)
        fault("bridge.left.dst", 0)
        fault("bridge.right.strict", False)
        for window in [239, 240]:
            requests.append(dict(self.req, query=dict(self.q, window=window)))
        for i in range(3):
            facts = list(self.q["facts"])
            facts.pop(i)
            requests.append(dict(self.req, query=dict(self.q, facts=facts)))
        answers = [row[0] for row in lean_check(requests, "teach")]
        self.assertEqual(answers[0]["bytes"], 176)
        self.assertTrue(answers[0]["closes"])
        self.assertEqual(answers[-4], answers[0])
        for bad in answers[1:-4]:
            self.assertEqual((bad["admit"], bad["closes"], bad["context"]), (False, False, ""))
        for incomplete in answers[-3:]:
            self.assertTrue(incomplete["admit"])
            self.assertFalse(incomplete["closes"])

    def test_admission_hides_teacher(self):
        self.assertNotIn("closes", lean_check([self.req])[0][0])
        with self.assertRaises(RuntimeError):
            lean_check([dict(self.req, query=dict(self.q, window=-1))])

    def test_teacher_matches_symbolic_and_prefilter(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        dataset = [generate(i) for i in range(16)]
        populate(db, dataset)
        raw = [lookup(db, s["query"]) for s in dataset]
        reduced = [lookup(db, s["query"], prefilter=True) for s in dataset]
        checked = lean_check(raw + reduced, "teach")
        for i, req in enumerate(raw):
            checks = checked[i]
            self.assertEqual(len(req["query"]["facts"]), 13)
            self.assertEqual(len(eligible(req, checks)), 5)
            good = [c["key"] for c in checks if c["closes"]]
            self.assertEqual(good, [c["key"] for c in checked[i+len(raw)] if c["closes"]])
            ps = eligible(req, checks)
            self.assertEqual(symbolic(req["query"], ps, "closure"), good[0] if good else None)

    def test_lookup_fails_closed_without_training_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            db = sqlite3.connect(path / "library.sqlite")
            self.db.backup(db)
            db.close()
            self.assertEqual(retrieve(path, self.q, "closure")["key"], 464)
            self.assertEqual(retrieve(path, dict(self.q, window=239), "closure"), {"status": "abstain"})
            guess = retrieve(path, self.q, "indexed")
            self.assertEqual(guess["status"], "unverified")
            self.assertNotIn("context", guess)

    def test_lattice_monotonicity_and_graph_shapes(self):
        from rankers import collate, features, lattice, new_model, predict
        import torch
        torch.set_num_threads(1)
        p = self.req["packets"][0]
        for n in range(4):
            q = dict(self.q, facts=self.q["facts"][:n])
            first, last = lattice(q, p)
            self.assertTrue(all(x[0] >= y[0] for x, y in zip(first, last)))
            self.assertEqual(sum(t[0] for t in last), 3 - n)
        ps = lookup(self.db, self.q)["packets"][:2]
        for arm in ("ldt", "cgrt", "scaffold"):
            model = new_model(arm).eval()
            one = features(self.q, [p], arm)
            two = features(self.q, ps, arm)
            self.assertEqual(tuple(model(collate([one, two])).shape), (2, 2))
            self.assertEqual(predict(model, arm, self.q, []), (None, []))


if __name__ == "__main__":
    unittest.main()
