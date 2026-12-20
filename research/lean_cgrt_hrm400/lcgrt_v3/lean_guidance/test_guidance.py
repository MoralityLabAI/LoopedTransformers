import asyncio
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lcgrt_v3.lean_mesh.context import Problem
from lcgrt_v3.lean_mesh.models import Mesh
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.service import query
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym.bridge import CertResult

from . import analogy, curate, library, planner, split, step, transfer, trial
from .mine import PROBES

STMT = """import Mathlib
def twice (x : Nat) := x+x
theorem identity_twice (x : Nat) : twice x = x+x := by
"""
TASK = Problem("demo", "Demo", "identity_twice", 3, "Demo.lean", "", STMT, ("Mathlib",))
EXAMPLE = ["Nat.test_example", ["Mathlib.Order.Foo", ["Nat", "twice"]]]
META = ["Ring.test_example", ["Mathlib.RingTheory.Example", ["Ring", "Nat"]]]


def small_bundle(tmp):
    root = Path(tmp)
    for path in ("fresh", "fit17", "decision", "premises"):
        (root / path).mkdir()
    split.save(root / "fresh/queries.json", [asdict(TASK)])
    split.save(
        root / "fresh/split.json",
        {"query_sha256": sha(root / "fresh/queries.json"), "query_modules": 1, "train_sha256": "data"},
    )
    torch.save(Mesh().state_dict(), root / "fit17/mesh.pt")
    split.save(
        root / "fit17/training.json",
        {"weights_sha256": sha(root / "fit17/mesh.pt"), "worker_modules": ["A"], "controller_modules": ["B"]},
    )
    torch.save(
        {"recursive": step.Recursive().state_dict(), "frequency": torch.ones(len(PROBES))},
        root / "decision/worker.pt",
    )
    split.save(
        root / "decision/worker.json",
        {"actions": PROBES, "worker_sha256": sha(root / "decision/worker.pt"), "source_sha256": "data"},
    )
    index = root / "geometry.jsonl"
    index.write_text("\n".join(json.dumps(x) for x in (EXAMPLE, META)), encoding="utf8")
    torch.save(library.Ranker().state_dict(), root / "premises/ranking.pt")
    split.save(
        root / "premises/ranking.json",
        {
            "index_sha256": sha(index),
            "modules": ["C"],
            "training_sha256": "data",
            "ranker_sha256": sha(root / "premises/ranking.pt"),
        },
    )
    return root


class TestGuidance(unittest.TestCase):
    def test_suffix_transfer_only_from_prior_declaration(self):
        prefix = """import Mathlib
theorem convert_left : P := by
  rw [map_left]
theorem convert_right : Q := by
"""
        p = Problem("sample", "Demo", "convert_right", 4, "Demo.lean", "", prefix, ("Mathlib",))
        out = analogy.propose(p)
        self.assertEqual(out[0]["tactics"], ["rw [map_right]"])
        self.assertLess(out[0]["line"], p.line)
        self.assertFalse(analogy.propose(p, byte_limit=2))

    def test_arguments_are_simultaneous_and_named_binders_stay_fixed(self):
        mapping = analogy.align(
            "theorem prior : scale k (F A) = scale k A := by", "theorem goal : scale k A = scale k B := by"
        )
        self.assertEqual(mapping, {"(F A)": "A", "A": "B"})
        self.assertEqual(
            analogy.replace_args("have := compose k A (A := F A)", mapping), "have := compose k B (A := A)"
        )
        self.assertFalse(analogy.align("theorem a : f A = f A := by", "theorem b : f B = f C := by"))
        self.assertFalse(analogy.align("theorem a : f A = f B := by", "theorem b : g X = f Y := by"))
        self.assertFalse(analogy.align("theorem a : f A = f B := by", "theorem b : f X ≤ f Y := by"))

    def test_analogy_filter_and_source_binding(self):
        class Gym:
            def certify_proof(self, statement, tactics, **kwargs):
                return CertResult(True, "ok", (), "wrong")

        for s in (
            "exact sorry",
            "have := by run_tac Foo",
            "exact a; trivial",
            "rw [x] -- hide",
            "exact (by admit)",
            "exact sorryAx",
            "run_cmd x",
        ):
            self.assertFalse(analogy.allowed(s))
            with self.assertRaises(ValueError):
                transfer.verify(Gym(), TASK, {"tactics": [s]})
        self.assertFalse(transfer.verify(Gym(), TASK, {"tactics": ["rfl"]})["matched"])

    def test_no_labels_or_later_declarations(self):
        sources = {
            f"Desingularization/{i}.lean": STMT + "  unfold twice\n  rfl\ndef later := 11\n"
            for i in (11, 12, 13)
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "split"
            split.prepare(sources, root, 1)
            tasks = split.problems(root / "queries.json")
            self.assertEqual(len(tasks), 1)
            text = (root / "queries.json").read_text(encoding="utf8")
            for k in ("actions", "later", "unfold", "rfl"):
                self.assertNotIn(k, text)
            excluded = {p.module for p in tasks.values()}
            train = json.loads((root / "training.json").read_bytes())
            self.assertTrue(excluded.isdisjoint(t["problem"]["module"] for t in train))
            self.assertEqual(len(train), 2)

    def test_repair_requires_residual_equality(self):
        row = {
            "candidate": {"tactics": ["rw [convert]"]},
            "passed": False,
            "reason": "unsolved goals\n⊢ x = y",
        }
        proposal = transfer.close_equality(row)
        self.assertEqual(proposal["tactics"], ["rw [convert]", "rfl"])
        self.assertEqual(row["candidate"]["tactics"], ["rw [convert]"])
        self.assertIsNone(transfer.close_equality({**row, "passed": True}))
        self.assertIsNone(transfer.close_equality({**row, "reason": "unknown identifier"}))
        self.assertIsNone(transfer.close_equality({**row, "candidate": proposal}))

    def test_lazy_analogies_skip_models_and_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = small_bundle(tmp)
            with (
                patch.object(curate, "load_model", side_effect=AssertionError),
                patch.object(library, "load", side_effect=AssertionError),
            ):
                service = curate.Experts(root, lazy=True)
                self.assertEqual(service.tasks[TASK.key], TASK)

    @unittest.skipUnless(find_spec("mcp"), "Requires the optional MCP package")
    def test_types_wait_for_lean_and_cache_results(self):
        calls = []

        class Gym:
            def ping(self):
                calls.append("ready")
                return {"ok": True}

            def env_inspect(self, name):
                calls.append(name)
                return {"type": {"pp": "True"}}

        async def run(root):
            app = curate.make_server(root, gym=Gym(), lazy=True)
            self.assertEqual(calls, [])
            for names in ([EXAMPLE[0]], [EXAMPLE[0], META[0]]):
                reply = await app.call_tool("mathlib_types", {"names": names})
                packet = reply[1]["packet"]
                self.assertEqual([e["name"] for e in packet], names)
                self.assertTrue(all(e["type"] == "True" for e in packet))
            self.assertEqual(calls, ["ready", EXAMPLE[0], META[0]])

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(run(small_bundle(tmp)))

    def test_same_state_excluded(self):
        row = {
            "history": [],
            "target": "∀ x, x = x",
            "variables": [],
            "n_goals": 1,
            "teacher": "intro",
            "results": {t: {"status": "same", "goals": 1} for t in PROBES},
        }
        row["results"]["intro"] = {"status": "ok", "goals": 1}
        row["results"]["rfl"] = {"status": "solved", "goals": 0}
        x, y, family = step.tensors([("k", "m", row)])
        self.assertEqual(x.shape, (1, step.DIM))
        self.assertEqual(int(y[0, : len(PROBES)].sum()), 2)
        self.assertEqual(int(y[0, len(PROBES) :].sum()), 1)
        self.assertTrue(int(family[0]) >= 0)

    def test_ranker_padding_and_gradient(self):
        net = library.Ranker()
        x = torch.randn(2, 7, library.D)
        mask = torch.zeros((2, 7), dtype=torch.bool)
        mask[:, :3] = True
        scores = net(x, mask)
        scores[mask].sum().backward()
        self.assertTrue(net.update.weight.grad.abs().sum() > 0)
        x[:, 3:] = 500
        torch.testing.assert_close(scores[mask], net(x, mask)[mask])

    def test_index_scope_and_lookup(self):
        self.assertFalse(library.admitted("a", "Mathlib.Algebra.Foo"))
        self.assertFalse(library.admitted("X.sorry", "Mathlib.Order.Foo"))
        self.assertFalse(library.admitted("A.f.eq_1", "Mathlib.LinearAlgebra.Foo"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = small_bundle(tmp)
            expert = curate.Experts(folder)
            rows = library.rank(expert.lib, expert.net, "", "twice", [], False)
            self.assertEqual(rows[0]["name"], EXAMPLE[0])
            for mode in ("hybrid", "lexical"):
                data = expert.context("demo", "", [], [], 1, mode, 400)
                self.assertEqual(data["evidence_bytes"], size(data["packet"]))
                self.assertLessEqual(size(data["packet"]), 400)
                self.assertEqual(set(data["scores"]), set(PROBES))
            (folder / "geometry.jsonl").write_text("[]")
            with self.assertRaises(ValueError):
                curate.Experts(folder)

    def test_packet_counted_in_bytes(self):
        local = [{"name": "local", "source": "line 1", "signature": "∀ α, α → α"}]
        self.assertEqual(curate.packet(local, [], size(local)), local)
        self.assertFalse(curate.packet(local, [], size(local) - 1))
        self.assertEqual(curate.packet(local, local, 1000), local)

    def test_script_limit_and_language(self):
        self.assertEqual(
            planner.parse_script("constructor\nexact h₁\nexact h₂"), ["constructor", "exact h₁", "exact h₂"]
        )
        self.assertEqual(planner.parse_script("intro x\n#eval 2\nexact x"), ["intro x"])
        self.assertEqual(planner.parse_script("intro\n" * 10), ["intro"] * 5)
        for bad in (
            "exact sorry",
            "exact (by run_tac X)",
            "exact sorryAx",
            "exact h; rfl",
            "set_option maxHeartbeats 0",
            "exact h\n#eval x",
            "exact (by admit)",
        ):
            self.assertFalse(planner.permitted(bad), bad)

    def test_script_reuses_cheap_child_once(self):
        root = SimpleNamespace(
            state_id="r", state_hash="r", goals=[SimpleNamespace(target="True", variables=[])], n_goals=1
        )
        child = SimpleNamespace(
            state_id="c", state_hash="c", goals=[SimpleNamespace(target="True", variables=[])], n_goals=1
        )

        class Gym:
            def step(self, key, tac):
                if key == "r" and tac == "intro":
                    return SimpleNamespace(status="ok", next_state_hash="c", next_raw_state=child)
                return SimpleNamespace(
                    status="solved" if key == "c" and tac == "trivial" else "err", next_state_hash=None
                )

            def certify_proof(self, unused, tactics, **kwargs):
                sha = hashlib.sha256(source_for(TASK, tactics).encode()).hexdigest()
                return CertResult(True, "ok", (), sha)

        async def lookup(*args, **kwargs):
            return {"packet": [], "evidence_bytes": 2, "scores": {"intro": 1.0, "rfl": 0.1}}

        def generate(messages):
            return {"choices": [{"message": {"content": "intro\ntrivial"}}], "usage": {"total_tokens": 31}}

        with patch.object(planner, "query", lookup):
            result = asyncio.run(planner.solve(Gym(), None, TASK, root, "hybrid", generate, budget=4))
        self.assertTrue(result["accepted"])
        self.assertEqual(result["proof"], ["intro", "trivial"])
        self.assertEqual((result["kernel_calls"], result["mcp_calls"], result["model_calls"]), (3, 2, 1))

    def test_frozen_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            trial.freeze(path, {"keys": [1]})
            trial.freeze(path, {"keys": [1]})
            with self.assertRaises(ValueError):
                trial.freeze(path, {"keys": [2]})

    @unittest.skipUnless(find_spec("mcp"), "Requires the optional MCP package")
    def test_stdio_tools(self):
        async def run(root):
            async with curate.client(root) as session:
                tools = await session.list_tools()
                self.assertEqual(
                    {t.name for t in tools.tools},
                    {"lean_goals", "lean_context", "mathlib_premises", "lean_analogies"},
                )
                self.assertFalse(await transfer.proposals(session, TASK))
                r = await session.call_tool(
                    "mathlib_premises", arguments={"target": "twice", "variables": []}
                )
                self.assertEqual(r.structuredContent["premises"][0]["name"], EXAMPLE[0])
                r = await query(session, task_id="demo", target="twice", variables=[], history=[])
                self.assertEqual(r["policy"], "hybrid")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(run(small_bundle(tmp)))
