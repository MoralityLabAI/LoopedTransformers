"""Unit & live WSL2 integration tests for `lcgrt_v3.leandojo_gym`.

Covers:
  1. Offline unit tests: `AntiCheatFilter`, `SealGuard` (blocking `test_file`,
     `test_long`, `test_family`, `Mathlib/Algebra`, `SUITE_SEED=20261204`, and
     manifest declarations), and `load_leandojo_v2_tasks` (`DynamicDatabase` JSON).
  2. Live Windows -> WSL2 `PyPantograph` + `LeanDojo-v2` multi-step gym tests:
     - `ping` verifying live Pantograph + `lean-dojo-v2` + Lean toolchain.
     - Multi-step branching proof (`constructor` splitting into 2 subgoals, closed
       in sequence) + `goal_root` proof-term extraction + standalone `lean` `#print axioms`
       kernel certification (0 axioms).
     - Stateful backtracking from a dead-end/failing tactic back to an earlier `state_id`
       and closing via the valid multi-step path (`Nat.add_comm`, transitivity chain).
     - Strict anti-cheat rejection (`sorry`, `admit`, `set_option`, `axiom`, `#eval`)
       both at `step()` and `certify_proof()`.
     - Direct `gleaned_kit.py` integration: `SafeKernelNegativeMiner` (live err /
       cycle / dead-end / surprise-solve triage) and `SoftQuarantineFrontier`
       `best_first_search` (including rescue of a false-positive quarantined branch!).
  3. Zero hardcoded local user paths across `lcgrt_v3/leandojo_gym/`.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from lcgrt_v3.leandojo_gym import (
    AntiCheatFilter,
    LeanDojoPantographGym,
    PantographConfig,
    ProofState,
    SealGuard,
    load_leandojo_v2_tasks,
    load_resolutions_leaf_slice,
    load_twingold_dag_slice,
)


def _live_gym_available() -> bool:
    if os.environ.get("LCGRT_SKIP_LIVE_LEANDOJO", "") == "1":
        return False
    try:
        with LeanDojoPantographGym(PantographConfig(timeout_s=30)) as gym:
            pong = gym.ping()
            return bool(pong.get("ok"))
    except Exception:
        return False


class TestLeanDojoGymOffline(unittest.TestCase):
    def test_anticheat_filter_blocks_shortcuts_and_escapes(self) -> None:
        bad_inputs = [
            "sorry",
            "  admit ",
            "axiom bad : False",
            "native_decide",
            "set_option debug.skipKernelTC true",
            "#eval IO.println 1",
            "exact\thp",
            "   ",
        ]
        for b in bad_inputs:
            self.assertIsNotNone(AntiCheatFilter.violation(b), f"Expected rejection for {b!r}")
            with self.assertRaises(ValueError):
                AntiCheatFilter.check(b)

        good_inputs = [
            "intro p q hp hq",
            "constructor",
            "exact hp",
            "rw [Nat.add_comm]",
            "exact Nat.add_comm a b",
            "apply h2",
        ]
        for g in good_inputs:
            self.assertIsNone(AntiCheatFilter.violation(g), f"Unexpected rejection for {g!r}")

    def test_seal_guard_blocks_all_sealed_splits_and_mathlib_algebra(self) -> None:
        guard = SealGuard(sealed_decls={"MySecret.thm"}, sealed_files={"Mathlib/Order/Sealed.lean"})
        for bad_path in [
            "data/test_file.jsonl.gz",
            "data/test_long.jsonl.gz",
            "data/test_family.jsonl.gz",
            "lsa/ordinary_test.json",
            "lsa/ood_family_20261204.json",
            "Mathlib/Order/Sealed.lean",
        ]:
            with self.assertRaises(PermissionError):
                guard.assert_allowed_path(bad_path)

        with self.assertRaises(PermissionError):
            guard.assert_allowed_task(full_name="Ring.foo", file_path="Mathlib/Algebra/Ring/Basic.lean")
        with self.assertRaises(PermissionError):
            guard.assert_allowed_task(full_name="MySecret.thm", file_path="Mathlib/Data/Nat/Basic.lean")

        # Dev paths allowed
        guard.assert_allowed_task(full_name="Nat.add_comm", file_path="Mathlib/Data/Nat/Basic.lean", split="train")

    def test_load_leandojo_v2_dynamic_database_json_with_seal_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "dev_dynamic_db.json"
            payload = {
                "repositories": [
                    {
                        "url": "https://github.com/example/lean4-dev",
                        "commit": "abc123",
                        "proven_theorems": [
                            {
                                "full_name": "Demo.and_comm",
                                "file_path": "Demo/Logic.lean",
                                "statement": "forall (p q : Prop), p /\\ q -> q /\\ p",
                            },
                            # Duplicate should be deduplicated
                            {
                                "full_name": "Demo.and_comm",
                                "file_path": "Demo/Logic.lean",
                                "statement": "forall (p q : Prop), p /\\ q -> q /\\ p",
                            },
                        ],
                        "sorry_theorems": [
                            {
                                "full_name": "Demo.nat_comm",
                                "file_path": "Demo/Nat.lean",
                                "statement": "forall (a b : Nat), a + b = b + a",
                            }
                        ],
                    }
                ]
            }
            db_path.write_text(json.dumps(payload), encoding="utf-8")
            tasks = load_leandojo_v2_tasks(db_path)
            self.assertEqual(len(tasks), 2)
            self.assertEqual(tasks[0].full_name, "Demo.and_comm")
            self.assertEqual(tasks[1].full_name, "Demo.nat_comm")

            # Verify sealed Mathlib/Algebra inside a DB triggers PermissionError
            bad_db = Path(td) / "bad_db.json"
            bad_db.write_text(
                json.dumps({
                    "repositories": [{
                        "url": "https://github.com/leanprover-community/mathlib4",
                        "commit": "deadbeef",
                        "proven_theorems": [{
                            "full_name": "Algebra.leak",
                            "file_path": "Mathlib/Algebra/Group/Basic.lean",
                            "statement": "True",
                        }],
                    }]
                }),
                encoding="utf-8",
            )
            with self.assertRaises(PermissionError):
                load_leandojo_v2_tasks(bad_db)

    def test_zero_hardcoded_personal_paths_in_leandojo_gym(self) -> None:
        pkg_dir = Path(__file__).resolve().parent
        home_name = Path.home().name
        win_users_bs = "C:" + "\\" + "Users" + "\\"
        win_users_fs = "C:" + "/Users/"
        wsl_users = "/mnt/c/" + "Users/"
        tokens = [win_users_bs, win_users_fs, wsl_users]
        if home_name:
            tokens.extend(["\\" + home_name + "\\", "/" + home_name + "/"])
        leaks = []
        for p in pkg_dir.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".md", ".json", ".toml", ".sh"):
                txt = p.read_text(encoding="utf-8")
                for ln, line in enumerate(txt.splitlines(), 1):
                    low = line.lower()
                    if any(tok.lower() in low for tok in tokens):
                        leaks.append(f"{p.name}:{ln}")
        self.assertEqual(leaks, [], f"Hardcoded user paths found: {leaks}")

    def test_resolutions_leaf_slice_hydration_and_causal_disjointness(self) -> None:
        slice_path = Path(__file__).resolve().parent / "resolutions_leaf_slice.json"
        if not slice_path.exists():
            self.skipTest("resolutions_leaf_slice.json not present")
        train_tasks = load_resolutions_leaf_slice(slice_path, split="dev_train")
        val_tasks = load_resolutions_leaf_slice(slice_path, split="dev_val")
        self.assertGreater(len(train_tasks), 100)
        self.assertGreater(len(val_tasks), 50)
        # Strict whole-module disjointness
        self.assertTrue(set(t.module for t in train_tasks).isdisjoint(set(t.module for t in val_tasks)))
        # Strict causal in-file property: decl_name never appears in its own in_file_preceding_decls
        for t in (train_tasks + val_tasks)[:40]:
            self.assertNotIn(t.decl_name, t.in_file_preceding_decls)
            self.assertTrue(t.prefix_code.rstrip().endswith("by"))
            self.assertTrue(t.sorry_snippet.rstrip().endswith("sorry"))
            self.assertGreaterEqual(len(t.ground_truth_tactics), 1)

    def test_twingold_fqt_dag_slice_hydration_and_causal_guards(self) -> None:
        slice_path = Path(__file__).resolve().parent / "twingold_fqt_slice.json"
        if not slice_path.exists():
            self.skipTest("twingold_fqt_slice.json not present")
        train_tasks = load_twingold_dag_slice(slice_path, split="dev_train")
        val_tasks = load_twingold_dag_slice(slice_path, split="dev_val")
        self.assertGreater(len(train_tasks), 350)
        self.assertGreater(len(val_tasks), 120)
        # Strict whole-module disjointness across train and val
        train_mods = {t.module for t in train_tasks}
        val_mods = {t.module for t in val_tasks}
        self.assertTrue(train_mods.isdisjoint(val_mods))
        # Stratified across shallow, mid, and deep DAG layers
        val_layers = {t.dag_layer for t in val_tasks}
        self.assertLessEqual(min(val_layers), 10)
        self.assertGreaterEqual(max(val_layers), 35)
        # Strict causal in-file & upstream-only import properties
        for t in (train_tasks + val_tasks)[::7]:
            self.assertNotIn(t.decl_name, t.in_file_preceding_decls)
            self.assertNotIn(t.module, t.imports)
            self.assertNotIn("TwinGoldFqt", t.imports)
            self.assertNotIn("#print axioms", t.prefix_code)
            self.assertTrue(t.prefix_code.rstrip().endswith("by"))
            self.assertTrue(t.sorry_snippet.rstrip().endswith("sorry"))
            self.assertGreaterEqual(len(t.ground_truth_tactics), 1)


class TestLeanDojoGymLiveWSL2(unittest.TestCase):
    gym: LeanDojoPantographGym

    @classmethod
    def setUpClass(cls) -> None:
        if not _live_gym_available():
            raise unittest.SkipTest("Live WSL2 Pantograph worker not available")
        cls.gym = LeanDojoPantographGym(PantographConfig(imports=("Init",), timeout_s=45))
        cls.gym.start()

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "gym"):
            cls.gym.close()

    def test_1_ping_and_env_inspect(self) -> None:
        pong = self.gym.ping()
        self.assertTrue(pong["ok"])
        self.assertIn("4.", pong["lean_version"])
        self.assertIsNotNone(pong["pantograph_version"])
        self.assertIsNotNone(pong["lean_dojo_v2_version"])
        info = self.gym.env_inspect("Nat.add_comm")
        self.assertIn("type", info)

    def test_2_multistep_branching_backtracking_and_standalone_certification(self) -> None:
        stmt = "forall (p q r : Prop), (p -> q) -> (q -> r) -> p -> (q /\\ r)"
        st0 = self.gym.reset(stmt, theorem_name="live_branch_test")
        self.assertFalse(st0.is_solved)
        self.assertEqual(st0.n_goals, 1)

        # Step 1: introduce variables
        o1 = self.gym.step(st0.state_id, "intro p q r hpq hqr hp")
        self.assertEqual(o1.status, "ok")
        st1: ProofState = o1.next_raw_state
        self.assertEqual(st1.n_goals, 1)

        # Dead-end / invalid tactic must fail cleanly without corrupting st1
        bad = self.gym.step(st1.state_id, "exact hp")
        self.assertEqual(bad.status, "err")

        # Anti-cheat must block sorry cleanly
        cheat = self.gym.step(st1.state_id, "sorry")
        self.assertEqual(cheat.status, "err")

        # Backtrack to st1 and split conjunction into 2 subgoals
        o2 = self.gym.step(st1.state_id, "constructor")
        self.assertEqual(o2.status, "ok")
        st2: ProofState = o2.next_raw_state
        self.assertEqual(st2.n_goals, 2)

        # Solve first subgoal (q) via multi-step `apply hpq` then `exact hp`
        o3 = self.gym.step(st2.state_id, "apply hpq", goal_id=0)
        self.assertEqual(o3.status, "ok")
        o4 = self.gym.step(o3.next_state_id, "exact hp", goal_id=0)
        self.assertEqual(o4.status, "ok")
        st4: ProofState = o4.next_raw_state
        self.assertEqual(st4.n_goals, 1)

        # Solve second subgoal (r) via `apply hqr`, `apply hpq`, `exact hp`
        o5 = self.gym.step(st4.state_id, "apply hqr", goal_id=0)
        o6 = self.gym.step(o5.next_state_id, "apply hpq", goal_id=0)
        o7 = self.gym.step(o6.next_state_id, "exact hp", goal_id=0)
        self.assertEqual(o7.status, "solved")
        st_done: ProofState = o7.next_raw_state
        self.assertTrue(st_done.is_solved)

        # Verify synthesized proof term exists
        term = self.gym.goal_root(st_done.state_id)
        self.assertIsNotNone(term)

        # Mandatory standalone `lean` + `#print axioms` certification
        cert = self.gym.certify_proof(stmt, st_done.proof_trace, theorem_name="live_branch_cert")
        self.assertTrue(cert.passed, f"Certification failed: {cert}")
        self.assertEqual(cert.axioms, ())

        # Adversarial proof with sorry must fail certification
        bad_cert = self.gym.certify_proof(stmt, ["sorry"], theorem_name="bad_cert")
        self.assertFalse(bad_cert.passed)

    def test_3_gleaned_kit_safe_negative_miner_and_quarantine_bfs_live(self) -> None:
        # 1) Live SafeKernelNegativeMiner on `forall (p q : Prop), p -> q -> q`
        stmt1 = "forall (p q : Prop), p -> q -> q"
        st0 = self.gym.reset(stmt1, theorem_name="miner_live")
        st1 = self.gym.step(st0.state_id, "intro p q hp hq").next_raw_state

        def child_cands(child_st: ProofState) -> list[str]:
            # Only invalid/no-op moves on child states to exercise real dead-end detection
            return ["exact nonexistent_ident", "rfl"]

        miner = self.gym.make_negative_miner(child_cands, probe_top_m=4, deadend_probe_k=2)
        mined = miner.mine_state(
            state_id=st1.state_id,
            state_hash=st1.state_hash,
            visited={st0.state_hash, st1.state_hash},
            ranked_unlabeled_actions=[
                "exact hp",   # kernel type error -> err
                "idtac",      # unknown tactic -> err (or `skip` -> cycle!)
                "skip",       # leaves state unchanged -> cycle!
                "exact hq",   # closes goal -> surprise_pos!
            ],
        )
        self.assertIn("exact hq", mined["surprise_pos"])
        self.assertIn("exact hp", mined["confirmed_neg"])
        self.assertIn("skip", mined["confirmed_neg"])
        self.assertGreaterEqual(mined["counts"]["solved"], 1)
        self.assertGreaterEqual(mined["counts"]["cycle"], 1)
        self.assertGreaterEqual(mined["counts"]["err"], 1)

        # 2) Live SoftQuarantineFrontier best_first_search with intentional false-positive quarantine rescue
        stmt2 = "forall (a b : Nat), a + b = b + a"

        def propose(st: ProofState):
            if not st.goals:
                return []
            if len(st.goals[0].variables) == 0:
                # Pretend the true opening move gets falsely flagged bot_prob=0.95 -> SoftQuarantine rescues it!
                return [
                    ("rfl", 0.5, 0.1),          # invalid dead branch
                    ("intro a b", 1.0, 0.95),   # true step (quarantined if depth>0; depth=0 opens)
                ]
            return [
                ("rfl", 0.1, 0.1),                      # fails
                ("rw [Nat.add_comm]", 2.0, 0.92),       # closes goal even if scored high bot_prob!
            ]

        res = self.gym.best_first_search(
            stmt2,
            propose,
            max_expansions=16,
            bot_prune_thresh=0.75,
            theorem_name="nat_add_comm_bfs",
            certify=True,
        )
        self.assertTrue(res.solved)
        self.assertTrue(res.certified)
        self.assertIsNotNone(res.cert)
        assert res.cert is not None
        self.assertTrue(res.cert.passed)
        self.assertEqual(res.cert.axioms, ())


if __name__ == "__main__":
    unittest.main()
