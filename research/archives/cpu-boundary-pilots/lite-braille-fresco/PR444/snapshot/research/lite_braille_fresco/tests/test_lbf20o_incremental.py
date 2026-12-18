"""Unit and regression tests for LBF-20O incremental boundary inference and staged routing."""
from __future__ import annotations

import collections
import sys
import tempfile
import unittest
from pathlib import Path

_LBF_DIR = Path(__file__).resolve().parent.parent
if str(_LBF_DIR) not in sys.path:
    sys.path.insert(0, str(_LBF_DIR))

from lbf20n_boundary import Cap, Case  # noqa: E402
from lbf20n_oracle import brute_support, validate_witness  # noqa: E402
from lbf20o_incremental import (  # noqa: E402
    IncrementalBoundaryEngine,
    build_stream,
    chain_hyper_oracle,
    execute_stream_arm,
    make_chain6_case,
    make_mixed_hyper_case,
    make_ring4_case,
    run_20o_campaign,
    run_incremental_audit,
    run_staged_dispatcher,
)


class TestLBF20OIncremental(unittest.TestCase):
    def test_incremental_exhaustive_audit(self) -> None:
        res = run_incremental_audit()
        self.assertEqual(res["mismatches"], 0)
        self.assertEqual(res["systems"], 48)
        self.assertGreaterEqual(res["incremental_step_checks"], 2400)
        self.assertGreaterEqual(res["crossing_hyper_checks"], 8)
        self.assertGreaterEqual(res["transactional_rollback_checks"], 1)
        self.assertGreaterEqual(res["transactional_invalidate_checks"], 2)

    def test_repeated_query_zero_recomputed_messages(self) -> None:
        c = make_chain6_case("rep_zero", "local", 16, overlap2=False, seed=42)
        eng = IncrementalBoundaryEngine(c, collections.Counter(), use_comp_cache=True)
        q = {c.cut[0]: 1, c.cut[0] + 1 if (c.cut[0] + 1) < c.n else 0: 2}
        a1, w1, _ = eng.query_step(q, witness=True)
        a2, w2, sm2 = eng.query_step(q, witness=True)
        self.assertEqual(a1, a2)
        self.assertEqual(sm2["recomputed_messages"], 0)
        self.assertEqual(sm2["changed_factors"], 0)
        if any(a2):
            self.assertTrue(validate_witness(c.n, c.dom, c.edges, q, w2))

    def test_retraction_and_unsat_recovery_on_ring(self) -> None:
        c = make_ring4_case("ring_rec", "ring", 16, seed=77)
        qs = build_stream(c, 15, "alternating_unsat", seed=78)
        r_inc = execute_stream_arm(c, qs, "inc_boundary_cache")
        r_20n = execute_stream_arm(c, qs, "lbf20n_lru")
        self.assertEqual(r_inc["status"], "exact")
        self.assertEqual(r_inc["answers"], r_20n["answers"])
        # Step 2 is explicit UNSAT contradiction; step 3 & 5 must recover SAT!
        self.assertFalse(any(r_inc["answers"][2]))
        self.assertTrue(any(r_inc["answers"][0]))
        self.assertTrue(any(r_inc["answers"][5]))

    def test_localized_stream_message_reduction(self) -> None:
        c = make_chain6_case("loc_msg", "local", 32, overlap2=False, seed=101)
        qs = build_stream(c, 64, "local", seed=102)
        r_inc = execute_stream_arm(c, qs, "inc_boundary_cache")
        r_20n = execute_stream_arm(c, qs, "lbf20n_lru")
        self.assertEqual(r_inc["status"], "exact")
        self.assertEqual(r_inc["answers"], r_20n["answers"])
        # Must cut selector-message recomputation by > 50% on localized stream!
        self.assertLess(r_inc["recomputed_messages"], 0.5 * r_20n["recomputed_messages"])

    def test_mixed_crossing_hyper_oracle_and_incremental(self) -> None:
        c = make_mixed_hyper_case("mix_h", "mixed_hyper", 16, seed=303)
        qs = build_stream(c, 12, "local", seed=304)
        orc = chain_hyper_oracle(c, qs)
        r_inc = execute_stream_arm(c, qs, "inc_boundary_cache")
        r_20n = execute_stream_arm(c, qs, "lbf20n_lru")
        self.assertEqual(r_inc["status"], "exact")
        self.assertEqual(r_inc["answers"], orc)
        self.assertEqual(r_20n["answers"], orc)

    def test_disconnected_components_and_empty_cutset_incremental(self) -> None:
        c = Case("disc_inc", 4, (3, 3, 3, 3), ((0, 1, (1, 2, 0, 0)), (2, 3, (2, 1, 0, 0))), (), "edge")
        eng = IncrementalBoundaryEngine(c, collections.Counter(), use_comp_cache=True)
        for q in ({}, {0: 1}, {0: 1, 1: 2}, {0: 1}, {2: 1, 3: 1}, {}):
            want = brute_support(c.n, c.dom, c.edges, q)
            got, w, _ = eng.query_step(q, witness=True)
            self.assertEqual(got, want)
            self.assertEqual(w is not None, bool(any(want)))

    def test_staged_dispatcher_fixed_and_auto(self) -> None:
        c = make_chain6_case("disp_c", "local", 16, overlap2=False, seed=55)
        qs = build_stream(c, 16, "local", seed=56)
        rf = run_staged_dispatcher(c, qs, auto_cutset=False)
        ra = run_staged_dispatcher(c, qs, auto_cutset=True)
        r_ref = execute_stream_arm(c, qs, "lbf20n_lru")
        self.assertEqual(rf["status"], "exact")
        self.assertEqual(ra["status"], "exact")
        self.assertEqual(rf["answers"], r_ref["answers"])
        self.assertEqual(ra["answers"], r_ref["answers"])

    def test_smoke_20o_campaign_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke20o"
            s = run_20o_campaign(out, "smoke", retro_archive=None, mem_cap_gib=6.0, wall_cap_s=5.0)
            self.assertEqual(s["new_training_fits"], 0)
            self.assertEqual(s["audit"]["mismatches"], 0)
            self.assertEqual(s["counts"]["mismatches"], 0)
            self.assertTrue((out / "tasks.json").is_file())
            self.assertTrue((out / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
