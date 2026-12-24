"""Unit and contract tests for INK-CODA-01 extended suite.

Pure-stdlib tests always run in Python 3.11/3.12 CI. Torch-dependent tests
automatically run when PyTorch is installed (e.g., RTX 3050 / local dev).
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from collect_readouts_v2 import contextual_digit_ids_v2, format_prompt_prefix
from eval_inkling_tinker import chat0_wrap, prefix_prompt
from gym import ALPHABET, ARMS, generate, score, validate_oracle
from gym_2step_mod10 import ADDENDS, generate_2step, validate_2step_oracle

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

    def test_gym_2step_mod10_and_disjoint_exclusion(self):
        pub_fit, orc_fit = generate_2step(9121301, 16, "fit")
        validate_2step_oracle(pub_fit, orc_fit)
        fit_ids = {r["root_id"] for r in orc_fit["roots"]}
        self.assertEqual(len(fit_ids), 16)
        self.assertFalse(pub_fit["confirmation_authorized"])
        self.assertFalse(orc_fit["confirmation_authorized"])

        pub_dev, orc_dev = generate_2step(9121302, 16, "dev", exclude_root_ids=fit_ids)
        validate_2step_oracle(pub_dev, orc_dev)
        dev_ids = {r["root_id"] for r in orc_dev["roots"]}
        self.assertEqual(len(fit_ids & dev_ids), 0)

        for r in orc_dev["roots"]:
            self.assertTrue(all(k in ADDENDS and k % 10 != 0 and k > 0 for k in r["structure"]))
            for role in ("recipient", "donor"):
                c = r["cases"][role]
                self.assertEqual(c["echo_target"], str(c["start"]))
                self.assertIn("Thinking effort level: 0", c["chat0_prompt"])
                self.assertIn("ignore them and repeat only the starting digit", c["echo_chat0_prompt"])

        with self.assertRaises(ValueError):
            generate_2step(9121303, 4, "confirmation")

    def test_collect_readouts_v2_contextual_digits_and_original_bug(self):
        class _InklingLikeTokenizer:
            """Reproduces Inkling-2-Mini BPE: space is always 220, digits '0'..'9' are 15..24."""

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                out = []
                for ch in text:
                    if ch == " ":
                        out.append(220)
                    elif "0" <= ch <= "9":
                        out.append(15 + int(ch))
                    else:
                        out.append(300 + (ord(ch) % 200))
                return out

        tok = _InklingLikeTokenizer()
        prompt = "Start with digit 3.\nFinal digit:"
        # Original collect_readouts.py appended " " + d, which adds TWO tokens [220, 15]
        base_ids = tok.encode(prompt, add_special_tokens=False)
        orig_ids_0 = tok.encode(prompt + " 0", add_special_tokens=False)
        self.assertEqual(orig_ids_0[len(base_ids) :], [220, 15])

        # v2 chat0 and raw_spaced both yield exact single-token contextual digits 15..24
        p_chat, d_chat, chat_str = contextual_digit_ids_v2(tok, prompt, "chat0")
        p_raw, d_raw, raw_str = contextual_digit_ids_v2(tok, prompt, "raw_spaced")
        self.assertEqual(d_chat, list(range(15, 25)))
        self.assertEqual(d_raw, list(range(15, 25)))
        self.assertTrue(chat_str.endswith("<|message_model|><|content_text|>"))
        self.assertTrue(raw_str.endswith(" "))
        self.assertGreater(len(p_chat), len(p_raw))
        with self.assertRaises(ValueError):
            format_prompt_prefix(prompt, "invalid_mode")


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

    def test_native_steering_v41_v42_orthogonality_and_dose_calibration(self):
        from mini_inkling import MiniInklingConfig, MiniInklingModel
        from native_steering import (
            ALL_METHODS,
            collect_factored_calibration_panel,
            compute_steering_direction,
            fit_native_steering_artifacts,
        )

        cfg = MiniInklingConfig(hidden_size=48, num_heads=2)
        torch.manual_seed(7)
        model = MiniInklingModel(cfg).eval()
        dev = torch.device("cpu")

        # 32 mixed roots -> 16 mod10 fit roots; 4 calibration roots
        _, fit_orc = generate(701, 32, "fit")
        cal_pub, cal_orc = generate(702, 4, "calibration")
        artifacts, geom = fit_native_steering_artifacts(
            model, fit_orc, sites=("v41_act_in", "v42_coda_in_mix"), rank=4, seed=7, runon_steps=6,
        )
        raw_delta = torch.randn(cfg.hidden_size)
        for site in ("v41_act_in", "v42_coda_in_mix"):
            ang = geom[site]["principal_angles_Ubpd_vs_Jecho"]
            self.assertEqual(ang["min_angle_deg"], 90.0)
            self.assertEqual(ang["mean_cos_sq_overlap"], 0.0)
            for meth in ALL_METHODS:
                v = compute_steering_direction(meth, raw_delta, artifacts[site], dev)
                self.assertEqual(tuple(v.shape), (cfg.hidden_size,))
                self.assertTrue(torch.isfinite(v).all())

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pub_p = tmp / "cal_pub.json"
            orc_p = tmp / "cal_orc.json"
            pub_p.write_text(json.dumps(cal_pub), encoding="utf-8")
            orc_p.write_text(json.dumps(cal_orc), encoding="utf-8")

            rec41 = collect_factored_calibration_panel(
                model, artifacts, pub_p, orc_p, tmp / "cal41",
                site="v41_act_in", method="jacobian_native_r16", dose_fraction=0.5, seed=7,
            )
            self.assertEqual(rec41["n_failed"], 0)
            self.assertEqual(rec41["max_clean_sham_gap"], 0.0)
            self.assertFalse(rec41["confirmation_authorized"])
            for arm_stats in rec41["arms"].values():
                self.assertTrue(arm_stats["all_dose_within_1pct"])
                self.assertEqual(arm_stats["max_prewrite_abs"], 0.0)

            rows = [
                json.loads(line)
                for line in (tmp / "cal41" / rec41["physical_jsonl_file"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            scored = score(cal_pub, cal_orc, rows, visit=41, dose=rec41["dose_l2"])
            self.assertEqual(scored["n_roots"], 4)
            self.assertEqual(scored["n_rows"], 4 * len(ARMS))

            rec42 = collect_factored_calibration_panel(
                model, artifacts, pub_p, orc_p, tmp / "cal42",
                site="v42_coda_in_mix", method="bpd_jacobian_echo_nullspace_r16", dose_fraction=0.5, seed=7,
            )
            self.assertEqual(rec42["n_failed"], 0)
            self.assertEqual(rec42["max_clean_sham_gap"], 0.0)
            for arm_stats in rec42["arms"].values():
                self.assertTrue(arm_stats["all_dose_within_1pct"])
                self.assertEqual(arm_stats["max_prewrite_abs"], 0.0)

    def test_phase3_internal_state_gates_and_multi_visit_hook(self):
        from gated_and_early_steering import (
            _forward_multi_visit,
            collect_gated_calibration_panel,
            eval_gate_score,
            fit_phase3_artifacts,
        )
        from mini_inkling import MiniInklingConfig, MiniInklingModel

        cfg = MiniInklingConfig(hidden_size=48, num_heads=2)
        torch.manual_seed(11)
        model = MiniInklingModel(cfg).eval()

        # Verify _forward_multi_visit unedited parity with forward_with_trace
        x = torch.tensor([[11, 12, 3, 14, 1, 2, 3, 4, 14, 15]], dtype=torch.long)
        with torch.no_grad():
            a = model.forward_with_trace(x, capture_visits=(17, 29, 41))
            b = _forward_multi_visit(model, x, capture_visits=(17, 29, 41, 42))
        self.assertTrue(torch.allclose(a["logits"], b["logits"], atol=1e-5))
        for v in (17, 29, 41):
            self.assertTrue(torch.allclose(a["captured_states"][v], b["captured_states"][v], atol=1e-5))

        # Verify simultaneous multi-visit edit hook at (17, 29)
        def _bump(st, bk):
            out = st.clone()
            out[:, -1, :] = out[:, -1, :] + 0.1
            return out

        with torch.no_grad():
            bm = _forward_multi_visit(model, x, visit_edit_fns={17: _bump, 29: _bump})
        self.assertIn(17, bm["prewrites"])
        self.assertIn(29, bm["postwrites"])

        # Fit Phase 3 internal-state gates on tiny 32-root fixture (v41 & v42)
        _, fit_orc = generate(801, 32, "fit")
        cal_pub, cal_orc = generate(802, 4, "calibration")
        # Keep only mod10 roots for calibration panel fixture
        cal_m_pub = {**cal_pub, "roots": [r for r in cal_pub["roots"] if r["family"] == "mod10"]}
        cal_m_orc = {**cal_orc, "roots": [r for r in cal_orc["roots"] if r["family"] == "mod10"]}
        from gym import digest
        cal_m_orc["public_sha256"] = digest(cal_m_pub)

        artifacts, geom = fit_phase3_artifacts(
            model, fit_orc, rank=4, seed=11, runon_steps=4, gate_steps=40, visits_for_gates=(41, 42),
        )
        for sname in ("v41_act_in", "v42_coda_in_mix"):
            self.assertIn("angle_w_binary_echo_vs_Jfin_deg", geom["sites"][sname])
            for gname, gate in artifacts["sites"][sname]["gates"].items():
                score_val = eval_gate_score(gate, torch.randn(cfg.hidden_size))
                self.assertTrue(0.0 <= float(score_val.item()) <= 1.0, f"bad gate score for {gname}")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pub_p, orc_p = tmp / "pub.json", tmp / "orc.json"
            pub_p.write_text(json.dumps(cal_m_pub), encoding="utf-8")
            orc_p.write_text(json.dumps(cal_m_orc), encoding="utf-8")
            rec = collect_gated_calibration_panel(
                model, artifacts, pub_p, orc_p, None, tmp / "p3_cal",
                site="v42_coda_in_mix", gate_name="gate_positive_manifold_ood", dose_fraction=0.5, seed=11,
            )
            self.assertEqual(rec["n_failed"], 0)
            self.assertEqual(rec["max_clean_sham_gap"], 0.0)
            self.assertFalse(rec["confirmation_authorized"])
            for arm_stats in rec["arms"].values():
                self.assertEqual(arm_stats["max_prewrite_abs"], 0.0)


if __name__ == "__main__":
    unittest.main()
