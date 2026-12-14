"""Unit and contract tests for INK-CODA-01 extended suite.

Pure-stdlib tests always run in Python 3.11/3.12 CI. Torch-dependent tests
automatically run when PyTorch is installed (e.g., RTX 3050 / local dev).
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from eval_inkling_tinker import chat0_wrap, prefix_prompt
from gym import ALPHABET, ARMS, generate, score, validate_oracle

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class StdlibSuiteTests(unittest.TestCase):
    def test_prefix_prompt_exact_targets(self):
        pub, orc = generate(9121202, 4, "dev")
        validate_oracle(pub, orc)
        for root in orc["roots"]:
            c = root["cases"]["recipient"]
            p4, f4, i4 = prefix_prompt(root["family"], root["structure"], c["start"], 4)
            self.assertEqual(p4, c["prompt"])
            self.assertEqual(f4, c["final"])
            self.assertEqual(i4, c["intermediate"])
            p2, f2, i2 = prefix_prompt(root["family"], root["structure"], c["start"], 2)
            self.assertEqual(f2, c["intermediate"])
            self.assertEqual(i2, str(c["trace"][0]))
            self.assertIn("two steps", p2)
            w = chat0_wrap(p2)
            self.assertIn("Thinking effort level: 0", w)
            self.assertTrue(w.endswith("<|message_model|><|content_text|>"))


@unittest.skipUnless(HAS_TORCH, "torch not installed in pure-stdlib CI")
class TorchInstrumentTests(unittest.TestCase):
    def test_dose_calibration_bf16_within_1pct(self):
        from dose_calibration import calibrated, check_dose_tolerance, delivered_l2

        torch.manual_seed(0)
        pre = torch.randn(128, dtype=torch.bfloat16)
        direction = torch.randn(128, dtype=torch.float32)
        zero_out = calibrated(pre, direction, target_dose=0.0)
        self.assertEqual(delivered_l2(pre, zero_out), 0.0)
        self.assertTrue(torch.equal(pre, zero_out))
        for dose in (0.5, 1.0, 2.5):
            out = calibrated(pre, direction, target_dose=dose)
            self.assertEqual(out.dtype, torch.bfloat16)
            actual = delivered_l2(pre, out)
            self.assertTrue(check_dose_tolerance(actual, dose, 0.01), f"dose={dose} actual={actual}")

    def test_mini_inkling_topology_and_physical_contract(self):
        from collect_coda_localization import run_localization
        from collect_physical import collect_local
        from mini_inkling import MiniInklingConfig, MiniInklingModel, visit_address
        from readout_suite import run_tournament

        cfg = MiniInklingConfig(hidden_size=32, num_heads=2)
        self.assertEqual(visit_address(cfg, 17), (17, 0))
        self.assertEqual(visit_address(cfg, 29), (17, 1))
        self.assertEqual(visit_address(cfg, 41), (17, 2))
        self.assertEqual(visit_address(cfg, 42), (18, 0))
        self.assertEqual(visit_address(cfg, 47), (23, 0))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            torch.manual_seed(42)
            model = MiniInklingModel(cfg)
            ckpt = tmp / "mini.pt"
            torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, ckpt)
            for name, seed, count in (("fit", 101, 4), ("dev", 102, 4), ("cal", 103, 4)):
                p, o = generate(seed, count, "dev" if name == "dev" else ("fit" if name == "fit" else "calibration"))
                (tmp / f"{name}_pub.json").write_text(json.dumps(p), encoding="utf-8")
                (tmp / f"{name}_orc.json").write_text(json.dumps(o), encoding="utf-8")

            t_rep = run_tournament(
                ckpt, tmp / "fit_pub.json", tmp / "fit_orc.json",
                tmp / "dev_pub.json", tmp / "dev_orc.json", tmp / "readout", device_str="cpu",
            )
            self.assertIn("locked_causal_selection", t_rep)
            p_rec = collect_local(
                ckpt, tmp / "readout/fitted_translators.pt",
                tmp / "cal_pub.json", tmp / "cal_orc.json", tmp / "phys",
                visit=41, dose=1.0, device_str="cpu",
            )
            self.assertEqual(p_rec["n_failed_panels"], 0)
            self.assertEqual(p_rec["n_rows"], 4 * len(ARMS))
            # Verify README contract directly via gym.py score
            pub = json.loads((tmp / "cal_pub.json").read_text())
            orc = json.loads((tmp / "cal_orc.json").read_text())
            rows = [json.loads(line) for line in (tmp / "phys/physical_v41.jsonl").read_text().splitlines() if line.strip()]
            scored = score(pub, orc, rows, visit=41, dose=1.0)
            self.assertEqual(scored["n_roots"], 4)
            # Every active lane must pass physical dose + prewrite parity even on untrained fixture
            for p_row in p_rec["panels"]:
                self.assertEqual(p_row["clean_sham_max_abs"], 0.0)
                for arm in ("random_a", "random_b", "candidate"):
                    self.assertTrue(p_row["lanes"][arm]["dose_within_1pct"])
                    self.assertEqual(p_row["lanes"][arm]["prewrite_max_abs"], 0.0)
            loc = run_localization(
                ckpt, tmp / "readout/fitted_translators.pt",
                tmp / "dev_pub.json", tmp / "dev_orc.json", tmp / "loc",
                locked_visit=41, dose=1.0, device_str="cpu",
            )
            self.assertIn("coda_entry_v42_full_state_plus_bank", loc["arms"])
            self.assertIn("unrelated_behavior_preservation", loc)


if __name__ == "__main__":
    unittest.main()
