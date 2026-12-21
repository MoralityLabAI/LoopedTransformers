"""Unit & hygiene tests for Arm 5 (Storyworld Gallery & PrimeEnvs Variable-Topology Benchmark)."""
from __future__ import annotations

import json
import os
import re
import unittest
from pathlib import Path

import torch

from .build_storyworld_caches import HELD_OUT_GALLERY_WORLDS
from .graph_encoders import (
    E_TYPES,
    F_NODE,
    L_MAX,
    encode_prime_belief_tracking,
    encode_prime_graph_pathfinding,
    encode_prime_rule_switching,
    encode_storyworld_gallery_instance,
    encode_tshg03_episode,
)
from .models import build_arm5_models


class TestArm5StoryworldAndPrimeEnvs(unittest.TestCase):
    def test_param_matching_under_2pct_and_forward_shapes(self) -> None:
        for rm, nc in [("cls", 3), ("cls", 6), ("cand", 1)]:
            specs = build_arm5_models(readout_mode=rm, num_classes=nc)
            counts = {}
            x = torch.randn(2, L_MAX, F_NODE)
            nm = torch.ones(2, L_MAX, dtype=torch.bool)
            eo = torch.zeros(2, L_MAX, L_MAX, E_TYPES)
            eo[:, torch.arange(L_MAX), torch.arange(L_MAX), 0] = 1.0
            ne = torch.ones(2, L_MAX, L_MAX, dtype=torch.bool)
            ne[:, torch.arange(L_MAX), torch.arange(L_MAX)] = False
            ridx = torch.zeros(2, dtype=torch.long)

            for name, fn, kind in specs:
                m = fn()
                counts[name] = m.count_params()
                kw = {"K": 4, "return_trace": True} if kind == "loop2x2" else {"T_cycles": 2, "return_trace": True}
                out = m(x, nm, eo, ne, ridx if rm == "cls" else None, **kw)
                lg = out["logits"]
                if rm == "cls":
                    self.assertEqual(tuple(lg.shape), (2, nc))
                else:
                    self.assertEqual(tuple(lg.shape), (2, L_MAX))
                self.assertTrue(torch.isfinite(lg).all(), f"Non-finite output for {name}")
                if "Stab" in name:
                    spec = m.spectral_audit()
                    self.assertTrue(spec["has_adapter"])
                    self.assertLessEqual(spec["ws_sigma1"], 0.925)
                    self.assertEqual(spec["ws_sv_gt1"], 0)

            lo, hi = min(counts.values()), max(counts.values())
            spread_pct = 100.0 * (hi - lo) / lo
            self.assertLessEqual(spread_pct, 2.0, f"Param spread too large for {rm}/{nc}: {spread_pct:.2f}% ({counts})")

    def test_caches_integrity_disjoint_worlds_and_zero_sealed_access(self) -> None:
        cache_dir = Path(
            os.environ.get(
                "LCGRT_ARM5_CACHE_DIR",
                str(Path.home() / ".gemini" / "antigravity" / "scratch" / "lcgrt_arm5_cache"),
            )
        )
        tshg_p = cache_dir / "tshg03_hypergame_v1.json"
        gal_p = cache_dir / "storyworld_gallery_v1.json"
        prm_p = cache_dir / "primeenvs_v1.json"
        if not (tshg_p.exists() and gal_p.exists() and prm_p.exists()):
            self.skipTest("Arm 5 caches not built yet")

        tshg = json.loads(tshg_p.read_text(encoding="utf-8"))
        self.assertIn("train", tshg["splits"])
        self.assertIn("dev_r1_r5", tshg["splits"])
        self.assertIn("ood_24hop", tshg["splits"])
        self.assertNotIn("sealed_confirm", tshg["splits"])
        e0 = encode_tshg03_episode(tshg["splits"]["ood_24hop"][0])
        self.assertEqual(e0["x"].shape, (L_MAX, F_NODE))
        self.assertIn(e0["target"], (0, 1, 2))

        gal = json.loads(gal_p.read_text(encoding="utf-8"))
        self.assertEqual(len(gal["train_worlds"]) + len(gal["held_out_worlds"]), 20)
        self.assertTrue(set(gal["train_worlds"]).isdisjoint(set(gal["held_out_worlds"])))
        self.assertEqual(set(gal["held_out_worlds"]), set(HELD_OUT_GALLERY_WORLDS))
        train_w_seen = {r["world_id"] for r in gal["splits"]["train"]}
        ood_w_seen = {r["world_id"] for r in gal["splits"]["ood_unseen_all"]}
        self.assertTrue(train_w_seen.isdisjoint(ood_w_seen))
        eg = encode_storyworld_gallery_instance(gal["splits"]["ood_unseen_all"][0])
        self.assertGreater(int(eg["cand_mask"].sum()), 1)
        self.assertAlmostEqual(float(eg["target_dist_vec"].sum()), 1.0, places=4)

        prm = json.loads(prm_p.read_text(encoding="utf-8"))
        for aname, enc_fn in [
            ("prime_graph_pathfinding", encode_prime_graph_pathfinding),
            ("prime_rule_switching", encode_prime_rule_switching),
            ("prime_belief_tracking", encode_prime_belief_tracking),
        ]:
            sp = prm["arenas"][aname]
            self.assertGreater(len(sp["train"]), 50)
            row0 = sp["train"][0]
            enc = enc_fn(row0)
            self.assertEqual(enc["x"].shape, (L_MAX, F_NODE))

    def test_zero_personal_path_leaks(self) -> None:
        here = Path(__file__).resolve().parent
        bad = re.compile(r"C:\\Users\\|/Users/|/mnt/c/Users/|patri", re.IGNORECASE)
        for p in here.iterdir():
            if p.suffix.lower() in (".py", ".md", ".json", ".svg") and p.name != "test_arm5.py":
                txt = p.read_text(encoding="utf-8", errors="ignore")
                self.assertIsNone(bad.search(txt), f"Personal path leak in {p.name}")


if __name__ == "__main__":
    unittest.main()
