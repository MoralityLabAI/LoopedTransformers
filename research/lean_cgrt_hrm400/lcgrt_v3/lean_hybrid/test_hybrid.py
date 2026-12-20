import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from research_gym.core import (
    CandidateState,
    HybridProposal,
    SoundnessType,
    certify_and_apply,
)

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_mesh.context import Problem, rs
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_mesh.train import sha

from . import alignment, corpus, fit, pack, recover, retrieve, service, solve

PARENT = "import Mathlib\nnamespace Toy\ntheorem earlier (n : Nat) : n = n := by\n  rfl\nend Toy\n"
CHILD = "import Desingularization.First\ntheorem testable (n : Nat) : n = n := by\n  exact Toy.earlier n\n"
CASES = [
    (
        "Ideal.span_mono",
        ("Mathlib.RingTheory.Ideal.Span", "∀ {s t : Set R}, s ⊆ t → Ideal.span s ≤ Ideal.span t"),
    ),
    ("Ideal.span_le", ("Mathlib.RingTheory.Ideal.Span", "∀ {s : Set R}, Ideal.span s ≤ I ↔ s ⊆ I")),
    ("Nat.not_here", ("Outside.example", "True")),
]
TINY = [
    {
        "module": m,
        "name": "test_span",
        "header": "theorem test_span : Ideal.span s ≤ I := by",
        "references": [CASES[j][0]],
        "key": str(j),
    }
    for j, m in enumerate(("First", "Second"))
]


def fixture(tmp):
    root = Path(tmp)
    file = root / "index.jsonl"
    file.write_text("".join(json.dumps(x) + "\n" for x in CASES), encoding="utf8")
    return file


class TestData(unittest.TestCase):
    def test_transitive_exclusion(self):
        deps = {
            "base": set(),
            "query": {"base"},
            "dependent": {"query"},
            "later": {"dependent"},
            "other": {"base"},
            "cycle": {"cycle"},
            "missing": {"nope"},
        }
        self.assertEqual(corpus.independent(deps, {"query"}), {"base", "other"})

    def test_inline_keeps_boundary(self):
        t = rs.extract_tactic_theorems_from_source("Desingularization/Child.lean", CHILD)[0]
        p = corpus.inlined(t, PARENT)
        self.assertEqual(p.header, Problem.from_task(t).header)
        self.assertEqual(p.imports, ("Mathlib",))
        self.assertNotIn("exact Toy", p.prefix)
        self.assertIn("theorem earlier", p.prefix)
        self.assertIn("end LeanHybridParent", p.prefix)

    def test_minimal_slice(self):
        source = (
            PARENT
            + "theorem keep_me (n : Nat) : n = n := by\n  rfl\ndef x := keep_me 1\n"
            + CHILD.split("\n", 1)[1]
        )
        t = rs.extract_tactic_theorems_from_source("Desingularization/Child.lean", source)[-1]
        p = Problem.from_task(t)
        reduced, removed = recover.sliced(p)
        self.assertEqual([r["name"] for r in removed], ["earlier"])
        self.assertEqual(reduced.header, p.header)
        self.assertIn("theorem keep_me", reduced.prefix)

    def test_comments_do_not_supply_references(self):
        body = corpus.clean_actions(["rw [Ideal.span_le] -- Ideal.span_mono", "/- Ideal.span_mono -/"])
        self.assertEqual(corpus.labels(body, {r[0] for r in CASES}), ["Ideal.span_le"])

    def test_reject_mutated_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "training.json", TINY)
            plan = {
                "training_sha": sha(root / "training.json"),
                "query_modules": ["First"],
                "excluded_prior_modules": [],
            }
            save(root / "split.json", plan)
            with self.assertRaises(ValueError):
                retrieve.training(root)
            (root / "training.json").write_text("[]")
            with self.assertRaises(ValueError):
                retrieve.training(root)


class TestLattice(unittest.TestCase):
    def test_optimum_by_enumeration(self):
        for costs in itertools.product((1, 3, 6, None), repeat=4):
            for budget in range(12):
                score, indices = pack.best(costs, budget)
                values = []
                for mask in itertools.product([False, True], repeat=len(costs)):
                    ids = [i for i, t in enumerate(mask) if t]
                    if all(costs[i] is not None for i in ids) and sum(costs[i] for i in ids) <= budget:
                        values.append(sum(pack.rank_value(i) for i in ids))
                self.assertLessEqual(sum(costs[i] for i in indices), budget)
                self.assertEqual(score, max(values))

    def test_verified_budget_projection(self):
        c = CandidateState({"k": frozenset({"name", "signature"})})
        self.assertEqual(pack.project(c, {"k": 9}, 8).domains["k"], {"name"})
        self.assertEqual(pack.project(c, {"k": 9}, 9), c)
        fake = HybridProposal(c.eliminate("k", {"name"}), SoundnessType.ENV_SOUND_DEAD)
        decision = certify_and_apply(c, fake, policy=pack.POLICY, verifier_context=lambda p: False)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.after, c)

    def test_budget_escapes_and_duplicate(self):
        rows = [
            {"name": "x", "source": "α", "signature": 'a"b\\c\n≤ℕ'},
            {"name": "x", "source": "β", "signature": "q"},
            {"name": "y", "source": "γ", "signature": "∀ x, True"},
        ]
        for budget in range(2, 180):
            r = pack.pack(rows, budget, 2)
            self.assertEqual(size(r["packet"]), r["evidence_bytes"])
            self.assertLessEqual(r["evidence_bytes"], budget)
            self.assertEqual(len({e["name"] for e in r["packet"]}), len(r["packet"]))
            for item in r["packet"]:
                self.assertNotEqual(item["source"], "β")

    def test_weighted_counterexample(self):
        self.assertEqual(pack.best([8, 4, 4], 8), (583, (1, 2)))


class TestInstance(unittest.TestCase):
    def test_grounded_steps(self):
        header = "theorem ex {R : Type} [Complete (Span.of R) R] : Span.of R = x := by"
        entries = [
            {"name": "Complete.apply", "signature": "∀ {A B : Type}, Complete A B → A • ⊤ = x"},
            {"name": "Span.smul", "signature": "∀ X Y, X • Y = X * Y"},
            {"name": "Unrelated.smul", "signature": "∀ X Y, X • Y = X * Y"},
            {"name": "Span.top", "signature": "∀ X, X * ⊤ = X"},
        ]
        result = alignment.propose(header, entries)
        self.assertEqual(len(result), 1)
        self.assertEqual(
            result[0]["tactic"],
            "simpa only [Span.smul, Span.top] using Complete.apply (inferInstance : Complete (Span.of R) R)",
        )
        self.assertFalse(alignment.propose(header.replace("Complete", "Other"), entries))
        self.assertFalse(alignment.propose(header.replace("Span.of R", "by skip"), entries))
        self.assertFalse(alignment.propose(header, [entries[1]] * 32 + entries))

    def test_prevent_forged_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            types = fixture(tmp)
            p = Problem.from_task(
                rs.extract_tactic_theorems_from_source("Desingularization/T.lean", PARENT)[0]
            )
            info = {"types_sha256": sha(types), "ranking": [CASES[0][0]], "proposals": []}
            self.assertEqual(solve.check_steps(p, types, info), [])
            with self.assertRaises(ValueError):
                solve.check_steps(p, types, {**info, "proposals": [{"tactic": "exact unsafe"}]})
            with self.assertRaises(ValueError):
                solve.check_steps(p, types, {**info, "ranking": ["missing"]})


class TestWorkers(unittest.TestCase):
    def test_masked_context(self):
        network = fit.Loop().eval()
        x = torch.randn(1, 4, retrieve.DIM)
        mask = torch.tensor([[True, False, True, False]])
        initial = network(x, mask)
        x[~mask] = 100
        torch.testing.assert_close(initial, network(x, mask))
        self.assertLess(initial[0, 1], -5000)
        network(x, mask).sum().backward()
        self.assertGreater(float(network.message.weight.grad.norm()), 0)

    def test_index_and_excluded_votes(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = retrieve.Index(fixture(tmp), TINY)
            self.assertEqual(len(lib.names), 2)
            scores, _ = lib.scores("test_span", TINY[0]["header"], exclude="First")
            self.assertEqual(scores[2][0], 0.0)
            self.assertEqual(scores[3][0], 0.0)
            self.assertGreater(scores[2][1], 0.0)
            ids, features = lib.candidates("test_span", TINY[0]["header"], exclude="First")
            self.assertEqual(features.shape, (len(ids), retrieve.DIM))
            self.assertTrue(np.isfinite(features).all())
            alt = retrieve.Index(
                Path(tmp) / "index.jsonl", [{**TINY[0], "references": [CASES[1][0]]}, TINY[1]]
            )
            ids2, features2 = alt.candidates("test_span", TINY[0]["header"], exclude="First")
            self.assertEqual(ids, ids2)
            np.testing.assert_equal(features, features2)

    def test_trained_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = fixture(tmp)
            root = Path(tmp)
            save(root / "training.json", TINY)
            save(
                root / "split.json",
                {
                    "training_sha": sha(root / "training.json"),
                    "query_modules": [],
                    "excluded_prior_modules": [],
                },
            )
            fit.fit(root, file, root / "fit", epochs=1)
            predictor = fit.Retriever(root, file, root / "fit")
            pred = predictor.rankings("span", "Ideal.span s ≤ I")
            self.assertEqual(set(pred), set(fit.POLICIES))
            for ranking in pred.values():
                self.assertEqual(set(ranking), {0, 1})
            raw = service.entries(predictor.lib, pred["loop"])
            self.assertTrue(all(e["signature"] for e in raw))
            file.write_text("[]")
            with self.assertRaises(ValueError):
                fit.Retriever(root, file, root / "fit")

    def test_bound_user_inputs(self):
        for args in (("", "", [], "unknown"), ("", "", [["bad"]], "loop"), ("", "x" * 40000, [], "loop")):
            with self.assertRaises(ValueError):
                service.validate(*args)
