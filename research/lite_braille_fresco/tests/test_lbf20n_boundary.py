"""Unit and regression tests for LBF-20N expanded exact boundary-factor inference."""
from __future__ import annotations

import collections
import sys
import tempfile
import unittest
from pathlib import Path

_LBF_DIR = Path(__file__).resolve().parent.parent
if str(_LBF_DIR) not in sys.path:
    sys.path.insert(0, str(_LBF_DIR))

from lbf20n_boundary import (  # noqa: E402
    BoundaryEngine,
    Cap,
    Case,
    DirectEngine,
    TransferDPArm,
    discover_cutset,
    execute_arm,
    generate_dev_stress_cohort,
    generate_query_stream,
    generate_scale_cohort,
    run_campaign,
    run_exhaustive_audit,
)
from lbf20n_oracle import (  # noqa: E402
    FULL,
    brute_support,
    dfs_support_oracle,
    transfer_dp_oracle,
    validate_witness,
)


class TestLBF20NBoundary(unittest.TestCase):
    def test_exhaustive_audit_passes(self) -> None:
        res = run_exhaustive_audit()
        self.assertEqual(res["systems"], 72)
        self.assertEqual(res["mismatches"], 0)
        self.assertGreaterEqual(res["support_checks"], 5328)
        self.assertEqual(res["cross_component_checks"], 2)
        self.assertEqual(res["non_rectangular_checks"], 1)
        self.assertGreaterEqual(res["ternary_factor_checks"], 3)
        self.assertGreaterEqual(res["cap_checks"], 4)

    def test_cross_component_incompatible_evidence(self) -> None:
        c = Case("cross", 3, (3, 3, 3), ((0, 1, (1, 2, 0, 0)), (0, 2, (2, 1, 0, 0))), (0,), "neg")
        eng = BoundaryEngine(c, collections.Counter())
        sup, w = eng.answer({1: 1, 2: 1}, witness=True)
        self.assertEqual(sup, (0, 0, 0))
        self.assertIsNone(w)
        sup_sat, w_sat = eng.answer({1: 1}, witness=True)
        self.assertEqual(sup_sat, (1, 1, 2))
        self.assertTrue(validate_witness(c.n, c.dom, c.edges, {1: 1}, w_sat))

    def test_non_rectangular_boundary_projection(self) -> None:
        c = Case(
            "nonrect",
            3,
            (3, 3, 3),
            ((0, 1, (1, 2, 0, 0)), (0, 2, (3, 1, 0, 0)), (1, 2, (1, 3, 0, 0))),
            (0, 1),
            "neg",
        )
        eng = BoundaryEngine(c, collections.Counter())
        sup, w = eng.answer({}, witness=True)
        want = brute_support(c.n, c.dom, c.edges, {})
        self.assertEqual(sup, want)
        self.assertEqual(sup[2], 1)  # value 1 must NOT be falsely supported via Cartesian marginals
        self.assertTrue(validate_witness(c.n, c.dom, c.edges, {}, w))

    def test_arbitrary_masks_retractions_and_out_of_domain(self) -> None:
        c = Case(
            "masks",
            4,
            (7, 7, 7, 7),
            ((0, 1, (6, 5, 3, 0)), (1, 2, (3, 6, 5, 0)), (2, 3, (5, 3, 6, 0))),
            (1,),
            "edge",
        )
        eng = BoundaryEngine(c, collections.Counter(), lru_max=4)
        for q in ({}, {0: 3, 3: 6}, {0: 1}, {0: 8}, {2: 0}, {0: 3, 3: 6}, {}):
            want = brute_support(c.n, c.dom, c.edges, q)
            got, w = eng.answer(q, witness=True)
            self.assertEqual(got, want)
            self.assertEqual(w is not None, bool(any(want)))
            if w is not None:
                self.assertTrue(validate_witness(c.n, c.dom, c.edges, q, w))

    def test_lru_eviction_and_exactness(self) -> None:
        cases = generate_dev_stress_cohort(roots_per_family=1)
        c = cases[0][0]
        qs = generate_query_stream(c, 40, "adversarial_shift", seed=99)
        st_no = collections.Counter()
        st_lru = collections.Counter()
        e_no = BoundaryEngine(c, st_no, lru_max=0)
        e_lru = BoundaryEngine(c, st_lru, lru_max=2)
        ans_no = [e_no.answer(q)[0] for q in qs]
        ans_lru = [e_lru.answer(q)[0] for q in qs]
        self.assertEqual(ans_no, ans_lru)
        self.assertGreater(st_lru["query_evictions"], 0)

    def test_chain_and_ring_scaling_and_transfer_dp_oracle(self) -> None:
        cases = generate_scale_cohort(scales=(4, 8), roots_per_size=1)
        for c, qs in cases:
            is_ring = c.topology == "ring"
            oracle_ans = [transfer_dp_oracle(c.n, c.dom, c.edges, c.cut, q, is_ring=is_ring) for q in qs]
            eng_b = BoundaryEngine(c, collections.Counter(), lru_max=64)
            eng_dp = TransferDPArm(c, collections.Counter())
            for q, want in zip(qs, oracle_ans):
                gb, wb = eng_b.answer(q, witness=True)
                gd, wd = eng_dp.answer(q, witness=True)
                self.assertEqual(gb, want)
                self.assertEqual(gd, want)
                self.assertEqual(wb is not None, bool(any(want)))
                self.assertEqual(wd is not None, bool(any(want)))
                if any(want):
                    self.assertTrue(validate_witness(c.n, c.dom, c.edges, q, wb))
                    self.assertTrue(validate_witness(c.n, c.dom, c.edges, q, wd))
            if c.n <= 32:
                # Cross-check independent transfer_dp_oracle against independent AC+DFS oracle
                dfs_ans = [dfs_support_oracle(c.n, c.dom, c.edges, q) for q in qs[:2]]
                self.assertEqual(dfs_ans, oracle_ans[:2])

    def test_direct_bag8_solves_k7_where_bag6_caps(self) -> None:
        wide_cases = [c for c, _ in generate_dev_stress_cohort(roots_per_family=3) if c.root.startswith("dev_wide_k7")]
        self.assertTrue(wide_cases)
        c = wide_cases[0]
        with self.assertRaises(Cap):
            DirectEngine(c, collections.Counter(), 6)
        with self.assertRaises(Cap):
            BoundaryEngine(c, collections.Counter())
        d8 = DirectEngine(c, collections.Counter(), 8)
        sup, w = d8.answer({}, witness=True)
        self.assertTrue(any(sup))
        self.assertTrue(validate_witness(c.n, c.dom, c.edges, {}, w))

    def test_auto_cutset_discovery_includes_direct_fallback(self) -> None:
        # Small treewidth-3 graph: adaptive planner should accept direct empty cutset or valid small cut
        c = Case("small_tw", 5, (FULL,) * 5, ((0, 1, (14, 13, 11, 7)), (1, 2, (14, 13, 11, 7)), (2, 3, (14, 13, 11, 7)), (3, 4, (14, 13, 11, 7))), (0, 2), "auto")
        info = discover_cutset(c, "auto_adaptive")
        self.assertTrue(info["found"])
        res = execute_arm(c, [{}, {0: 1}], "boundary_auto")
        self.assertEqual(res["status"], "exact")
        self.assertEqual(res["answers"][0], brute_support(c.n, c.dom, c.edges, {}))

    def test_crossing_ternary_hyperfactor_exhaustive(self) -> None:
        c = Case(
            "crossing_ternary",
            3,
            (3, 3, 3),
            (),
            (0,),
            "audit",
            extra_factors=(((0, 1, 2), 1179681),),
        )
        # Specific regression from static review
        eng = BoundaryEngine(c, collections.Counter())
        self.assertEqual(eng.accounting["comp_crossing_extra_factors"], 1)
        got, w = eng.answer({0: 1, 1: 1}, witness=True)
        self.assertEqual(got, (1, 1, 1))
        self.assertTrue(validate_witness(c.n, c.dom, c.edges, {0: 1, 1: 1}, w, c.extra_factors))

        # Exhaustive check across all 8 cutsets and root/singleton/joint/multi-value queries
        qs = [{}] + [{i: m} for i in range(3) for m in (1, 2, 3)] + [{0: a, 1: b} for a in (1, 2) for b in (1, 2)]
        for cut in ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
            c_cut = Case(c.root, c.n, c.dom, c.edges, cut, c.family, extra_factors=c.extra_factors)
            eb = BoundaryEngine(c_cut, collections.Counter())
            for q in qs:
                want = brute_support(c_cut.n, c_cut.dom, c_cut.edges, q, c_cut.extra_factors)
                got_q, w_q = eb.answer(q, witness=True)
                self.assertEqual(got_q, want, (cut, q, want, got_q))
                self.assertEqual(w_q is not None, bool(any(want)))
                if w_q is not None:
                    self.assertTrue(validate_witness(c_cut.n, c_cut.dom, c_cut.edges, q, w_q, c_cut.extra_factors))
        # Automatic cutset discovery on crossing hyperfactor
        res_auto = execute_arm(c, qs, "boundary_auto")
        self.assertEqual(res_auto["status"], "exact")
        for q, got_q in zip(qs, res_auto["answers"]):
            self.assertEqual(got_q, brute_support(c.n, c.dom, c.edges, q, c.extra_factors))

    def test_arbitrary_arity_nonrectangular_and_incompatible_crossing_hyperfactors(self) -> None:
        # 4-ary crossing hyperfactor on (0, 1, 2, 3) + binary + incompatible second component (0, 4)
        # x0=0 => x1==x2 and x3==0; x0=1 => x1!=x2 and x3==1 (identical unary domains on {1,2,3} if not keyed!)
        mask4 = 0
        for a0 in range(2):
            for a1 in range(2):
                for a2 in range(2):
                    for a3 in range(2):
                        ok = (a1 == a2 and a3 == 0) if a0 == 0 else (a1 != a2 and a3 == 1)
                        if ok:
                            mask4 |= 1 << (a0 | (a1 << 2) | (a2 << 4) | (a3 << 6))
        # Second component {4, 5} with crossing ternary (0, 4, 5): requires x0==1 when x4==0 and x5==0
        mask3 = 0
        for a0 in range(2):
            for a4 in range(2):
                for a5 in range(2):
                    ok = (a0 == 1) if (a4 == 0 and a5 == 0) else (a0 == 0)
                    if ok:
                        mask3 |= 1 << (a0 | (a4 << 2) | (a5 << 4))
        c = Case(
            "hyper_4ary_cross",
            6,
            (3, 3, 3, 3, 3, 3),
            (),
            (0,),
            "audit",
            extra_factors=(((0, 1, 2, 3), mask4), ((0, 4, 5), mask3)),
        )
        eng = BoundaryEngine(c, collections.Counter())
        self.assertEqual(eng.accounting["comp_crossing_extra_factors"], 2)
        # Cache key must distinguish a0=0 vs a0=1 even though both leave full unary domains on {1,2,3}
        self.assertEqual(len(eng.units[0].base), 2)
        qs = [
            {},
            {3: 1},
            {3: 2},
            {3: 1, 4: 1, 5: 1},  # incompatible across the two crossing hyperfactor components!
            {1: 1, 2: 1, 4: 1, 5: 1},  # incompatible!
            {1: 1, 2: 2, 4: 1, 5: 1},  # compatible via x0=1
            {0: 3, 3: 3},
        ]
        for q in qs:
            want = brute_support(c.n, c.dom, c.edges, q, c.extra_factors)
            got, w = eng.answer(q, witness=True)
            self.assertEqual(got, want, (q, want, got))
            self.assertEqual(w is not None, bool(any(want)))
            if w is not None:
                self.assertTrue(validate_witness(c.n, c.dom, c.edges, q, w, c.extra_factors))
        # Also test auto cutset discovery with different cutsets
        res_auto = execute_arm(c, qs, "boundary_auto")
        self.assertEqual(res_auto["status"], "exact")
        for q, got in zip(qs, res_auto["answers"]):
            self.assertEqual(got, brute_support(c.n, c.dom, c.edges, q, c.extra_factors))

    def test_smoke_campaign_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke"
            summary = run_campaign(out, "smoke", retro_archive=None, mem_cap_gib=6.0, wall_cap_s=5.0)
            self.assertEqual(summary["new_training_fits"], 0)
            self.assertEqual(summary["audit"]["mismatches"], 0)
            self.assertTrue((out / "tasks.json").is_file())
            self.assertTrue((out / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
