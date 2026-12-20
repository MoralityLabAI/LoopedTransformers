import asyncio
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lcgrt_v3.leandojo_gym.bridge import CertResult

from .audit import collect
from .context import SLICE, Problem, declarations, make_graph, problems
from .director import parse
from .models import POLICIES, Mesh, objective
from .policy import Evidence, advise, pack, size
from .search import accept, selection, solve, source_for
from .service import client, custom_problem, query

PREFIX = """import Mathlib
def twice (x : Nat) := x + x
theorem earlier (n : Nat) : twice n = n + n := by
  rfl
theorem next_goal (x : Nat) : twice x = x + x := by
"""
TARGET = Problem("id", "Example", "next_goal", 5, "Example.lean", "", PREFIX, ("Mathlib",))


def cert(source, allowed=True):
    return CertResult(
        True, "ok", () if allowed else ("sorryAx",), hashlib.sha256(source.encode()).hexdigest()
    )


class MeshTest(unittest.TestCase):
    def test_statement_only(self):
        self.assertEqual([d.short_name for d in declarations(TARGET)], ["twice", "earlier"])
        graph = make_graph(TARGET, TARGET.header, [], [])
        encoded = json.dumps(graph["entries"])
        self.assertNotIn("rfl", encoded)
        self.assertNotIn("next_goal", encoded)
        self.assertIn("twice", encoded)
        self.assertNotIn("ground_truth_tactics", vars(TARGET))

    def test_same_short_name_retains_original_source(self):
        prefix = """import Mathlib
def Alpha.value (n : Nat) := n + 1
def Beta.value (n : Nat) := n + 2
theorem next_goal (x : Nat) : Alpha.value x = x + 1 := by
"""
        p = replace(TARGET, prefix=prefix, line=4)
        entries = make_graph(p, p.header, [], [])["entries"].values()
        names = {e["source"]: e["signature"].split()[1] for e in entries if e["name"] == "value"}
        self.assertEqual(names, {"Example:2": "Alpha.value", "Example:3": "Beta.value"})

    @unittest.skipUnless(find_spec("mcp"), "Optional MCP SDK unavailable")
    def test_actual_stdio(self):
        async def run(weights, custom):
            async with client(weights, custom) as session:
                response = await query(
                    session, task_id="custom", target="", variables=[], history=[], mode="mesh_ldt"
                )
                self.assertEqual(response["policy"], "mesh_ldt")
                self.assertEqual(response["evidence_bytes"], size(response["packet"]))
                self.assertNotIn("next_goal", json.dumps(response))
                with self.assertRaises(RuntimeError):
                    await query(session, task_id="missing", target="", variables=[], history=[])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.lean"
            path.write_text(PREFIX, encoding="utf8")
            weights = Path(tmp) / "mesh.pt"
            torch.save(Mesh().state_dict(), weights)
            asyncio.run(run(weights, path))

    def test_development_selection(self):
        selected = list(selection(problems(), 2))
        self.assertEqual(len(selected), 6)
        self.assertEqual(len({p.module for p in selected}), 3)
        self.assertEqual(min(p.line for p in selected), 9)

    def test_lattice(self):
        a, b = Evidence(frozenset({1, 2})), Evidence(frozenset({2, 3}))
        self.assertEqual((a & b).slots, {2})
        self.assertEqual((a | b).slots, {1, 2, 3})
        self.assertEqual(((a | b) & a), a)

    def test_byte_limit_is_utf8(self):
        graph = {"entries": {0: {"text": "∀ x, x ≤ x"}}}
        limit = size([{"slot": 0, **graph["entries"][0]}])
        self.assertEqual(len(pack(graph, [0], limit)), 1)
        self.assertFalse(pack(graph, [0], limit - 1))

    def test_all_policies_run_and_preserve_scope(self):
        model = Mesh().eval()
        for mode in POLICIES:
            reply = advise(model, TARGET, TARGET.header, [("x", "Nat")], [], mode, 220, 6)
            self.assertLessEqual(reply["evidence_bytes"], 220)
            self.assertLessEqual(len(reply["proposals"]), 6)
            self.assertNotIn("next_goal", json.dumps(reply))
            if mode.startswith("mesh"):
                self.assertAlmostEqual(sum(reply["router_dense_trm"]), 1, places=5)

    def test_gradient_and_padding(self):
        model = Mesh()
        x = torch.randn(2, 32, 40)
        mask = torch.zeros(2, 32, dtype=torch.bool)
        mask[:, 1:4] = True
        y = torch.tensor([3, 4])
        pos = torch.zeros_like(mask)
        pos[0, 1] = True
        pred = model(x, mask, "mesh")
        loss = objective(pred, mask, y, pos)
        loss.backward()
        for m in (model.dense, model.trm, model.router):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()))
        x[:, 4:, :] = 100
        after = model(x, mask, "mesh")
        torch.testing.assert_close(pred[0], after[0])
        torch.testing.assert_close(pred[1][mask], after[1][mask])

    def test_custom_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draft.lean"
            path.write_text(PREFIX, encoding="utf8")
            self.assertEqual(custom_problem(path).name, TARGET.name)
            for bad in (PREFIX + "  rfl", PREFIX.replace("  rfl", "  sorry"), "import Std\n" + PREFIX):
                path.write_text(bad, encoding="utf8")
                with self.assertRaises(ValueError):
                    custom_problem(path)

    def test_director_language(self):
        route, actions = parse(
            "trm\nexact h\nexact h\ntrivial\n#eval 3\nexact sorry\n"
            "simp [x] -- text\nset_option maxHeartbeats 0\nrw [← Nat.add_comm]"
        )
        self.assertEqual(route, "trm")
        self.assertEqual(actions, ["exact h", "trivial", "rw [← Nat.add_comm]"])

    def test_acceptance_requires_matching_source(self):
        source = source_for(TARGET, ["rfl"])
        self.assertTrue(accept(cert(source), source))
        self.assertFalse(accept(cert(source), source + " "))
        self.assertFalse(accept(cert(source, False), source))
        self.assertFalse(accept(CertResult(False, "error", ()), source))

    def test_proof_search_charges_failed_calls_and_rejects_bad_certificate(self):
        class Gym:
            def step(self, state, tactic):
                return SimpleNamespace(status="solved" if tactic == "rfl" else "err", next_state_hash=None)

            def certify_proof(self, statement, tactics, **kw):
                return cert("different source")

        root = SimpleNamespace(
            state_hash="r", state_id="r", goals=[SimpleNamespace(target="True", variables=[])], n_goals=1
        )

        async def response(*args, **kwargs):
            return {
                "evidence_bytes": 2,
                "proposals": [{"tactic": t, "cost": 0} for t in ("intro", "rfl", "simp")],
            }

        with patch(solve.__module__ + ".query", response):
            row = asyncio.run(
                solve(Gym(), None, TARGET, root, "mesh", budget=2, beam=3, max_depth=1, byte_limit=40)
            )
        self.assertFalse(row["accepted"])
        self.assertEqual(row["kernel_calls"], 2)
        self.assertFalse(row["certificates"][0]["matched"])

    def test_cascade_has_one_charge_and_no_duplicate_attempts(self):
        class Gym:
            def step(self, state, tactic):
                return SimpleNamespace(status="err", next_state_hash=None)

        root = SimpleNamespace(
            state_hash="r", state_id="r", goals=[SimpleNamespace(target="True", variables=[])], n_goals=1
        )

        async def response(*args, **kwargs):
            return {
                "evidence_bytes": 2,
                "packet": [],
                "proposals": [{"tactic": t, "cost": 0} for t in ("rfl", "simp")],
            }

        def generate(messages):
            return {"choices": [{"message": {"content": "rfl\nsimp\next"}}], "usage": {"total_tokens": 17}}

        with patch(solve.__module__ + ".query", response):
            row = asyncio.run(
                solve(
                    Gym(),
                    None,
                    TARGET,
                    root,
                    "cascade",
                    budget=10,
                    beam=3,
                    max_depth=2,
                    byte_limit=40,
                    generate=generate,
                )
            )
        self.assertEqual([r["tactic"] for r in row["steps"]], ["rfl", "simp", "ext"])
        self.assertEqual(
            (row["model_calls"], row["model_tokens"], row["mcp_calls"], row["evidence_bytes"]), (1, 17, 1, 2)
        )

    def test_routed_cascade_closes_known_fact_without_planning(self):
        class Gym:
            def step(self, state, tactic):
                return SimpleNamespace(
                    status="solved" if tactic == "exact h" else "err", next_state_hash=None
                )

            def certify_proof(self, statement, proof, **kwargs):
                return cert(source_for(TARGET, proof))

        root = SimpleNamespace(
            state_hash="r",
            state_id="r",
            goals=[SimpleNamespace(target="True", variables=[("h", "True")])],
            n_goals=1,
        )

        async def response(*args, **kwargs):
            return {"evidence_bytes": 2, "packet": [], "proposals": [{"tactic": "ext", "cost": 0}]}

        with patch(solve.__module__ + ".query", response):
            row = asyncio.run(
                solve(
                    Gym(), None, TARGET, root, "cascade_route", budget=2, beam=2, max_depth=1, byte_limit=40
                )
            )
        self.assertEqual(row["proof"], ["exact h"])
        self.assertEqual(row["model_calls"], 0)

    def test_missing_outcome_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            p = problems()[0]
            task = {
                "key": p.key,
                "module": p.module,
                "prefix_sha256": hashlib.sha256(p.prefix.encode()).hexdigest(),
            }
            metadata = {
                "dataset_sha256": hashlib.sha256(SLICE.read_bytes()).hexdigest(),
                "worker_modules": [],
                "controller_modules": [],
            }
            (path / "plan.json").write_text(
                json.dumps({"tasks": [task], "limits": {}, "training": metadata, "modes": ["mesh", "trm"]})
            )
            (path / "versions.json").write_text("{}")
            (path / "summary.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "Missing results"):
                collect([path])
