"""Coda-interface localization & unrelated-behavior preservation collector.

Holds schedule and context fixed on aligned donor/recipient roots and compares:
  1. `zero_sham`: exact identity control.
  2. `core_dose1_v17 / v29 / v41`: equal-dose (L2=1.0) calibrated candidate write
     at core visits 17, 29, 41 vs matched random sham.
  3. `full_state_no_bank_v42`: 100% donor residual state at coda entry (visit 42,
     layer 18), keeping recipient's `block_states` bank intact.
  4. `bank_only_v42`: recipient residual state intact, swapping ONLY donor's
     `block_states` bank at coda entry (visit 42, layer 18).
  5. `full_state_plus_bank_v42`: 100% donor residual state AND donor `block_states`
     bank at coda entry (full compatible state swap positive control!).
  6. `within_coda_v42..v47`: layer-by-layer donor state+bank localization across
     coda layers 18..23 (visits 42..47).
  7. `readout_only_no_edit`: candidate readout with zero activation write.
  8. Unrelated behavior preservation: tests whether the identical patch at the
     locked visit preserves unrelated start-digit echo (`TOK_QUERY_ECHO_START`)!
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from dose_calibration import calibrated
from gym import ALPHABET, CORE_VISITS, digest, summarize, validate_oracle
from mini_inkling import TOK_QUERY_ECHO_START, TOK_QUERY_FINAL, encode_root_case
from readout_suite import DIGIT_IDS, load_mini_inkling


@torch.inference_mode()
def run_localization(
    ckpt_path: Path,
    artifacts_path: Path,
    public_path: Path,
    oracle_path: Path,
    out_dir: Path,
    locked_visit: int = 41,
    dose: float = 1.0,
    device_str: str = "cuda",
    seed: int = 20261215,
) -> dict:
    t0 = time.monotonic()
    dev = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    model = load_mini_inkling(ckpt_path, dev)
    dtype = next(model.parameters()).dtype
    arts = torch.load(artifacts_path, map_location="cpu", weights_only=True)

    pub = json.loads(public_path.read_text(encoding="utf-8"))
    orc = json.loads(oracle_path.read_text(encoding="utf-8"))
    validate_oracle(pub, orc)

    coda_visits = (42, 43, 44, 45, 46, 47)
    all_cap_visits = tuple(sorted(set(CORE_VISITS) | set(coda_visits)))
    rng = np.random.default_rng(seed)

    arms_metrics: dict[str, list[dict]] = {}
    unrelated_records = []

    def eval_logits(logits_1d: torch.Tensor, donor_fin: str, recip_fin: str, clean_probs: torch.Tensor) -> dict:
        lp = logits_1d.float().log_softmax(-1)
        probs = lp.exp()
        top2 = lp.topk(2)
        tied = bool(top2.values[0].item() == top2.values[1].item())
        best = int(top2.indices[0].item())
        g = None if (tied or best not in DIGIT_IDS) else ALPHABET[best]
        tv = float(0.5 * (probs - clean_probs).abs().sum().item())
        return {
            "donor_final_hit": int(g == donor_fin),
            "recip_final_kept": int(g == recip_fin),
            "donor_final_logp": float(lp[int(donor_fin)].item()),
            "recip_final_logp": float(lp[int(recip_fin)].item()),
            "final_tv_vs_clean": tv,
        }

    for root in orc["roots"]:
        rid = root["root_id"]
        rec_c = root["cases"]["recipient"]
        don_c = root["cases"]["donor"]
        r_fin, d_fin = rec_c["final"], don_c["final"]

        x_rec = torch.tensor([encode_root_case(root["family"], root["structure"], rec_c["start"], TOK_QUERY_FINAL)],
                             dtype=torch.long, device=dev)
        x_don = torch.tensor([encode_root_case(root["family"], root["structure"], don_c["start"], TOK_QUERY_FINAL)],
                             dtype=torch.long, device=dev)
        tr_rec = model.forward_with_trace(x_rec, capture_visits=all_cap_visits)
        tr_don = model.forward_with_trace(x_don, capture_visits=all_cap_visits)
        clean_probs = tr_rec["logits"][0, -1].float().log_softmax(-1).exp()
        clean_ok = int(int(tr_rec["logits"][0, -1].argmax()) == int(r_fin))
        donor_ok = int(int(tr_don["logits"][0, -1].argmax()) == int(d_fin))

        def record(arm_name: str, logits_1d: torch.Tensor, extra: dict | None = None):
            m = eval_logits(logits_1d, d_fin, r_fin, clean_probs)
            m.update({"root_id": rid, "family": root["family"], "clean_ok": clean_ok, "donor_ok": donor_ok})
            if extra:
                m.update(extra)
            arms_metrics.setdefault(arm_name, []).append(m)

        # 1. Zero sham & readout-only (no activation write)
        record("zero_sham", tr_rec["logits"][0, -1])
        record("readout_only_no_edit", tr_rec["logits"][0, -1])

        # 2. Equal-dose core-only writes at visits 17, 29, 41 (candidate vs random sham)
        for v in CORE_VISITS:
            d_h = tr_don["captured_states"][v][0, -1].float()
            r_h = tr_rec["captured_states"][v][0, -1].float()
            cand_art = arts[f"v{v}_coda_compatible_translator"]
            L, R = cand_art["L"].to(dev), cand_art["R"].to(dev)
            rms_d = d_h.square().mean().clamp_min(1e-12).sqrt()
            rms_r = r_h.square().mean().clamp_min(1e-12).sqrt()
            cand_dir = rms_d * (d_h / rms_d + ((d_h / rms_d) @ L) @ R) - rms_r * (r_h / rms_r + ((r_h / rms_r) @ L) @ R)
            raw_dir = d_h - r_h
            rand_dir = torch.from_numpy(rng.normal(size=d_h.shape).astype(np.float32)).to(dev)

            for tag, direction in (
                (f"core_v{v}_raw_donor_dose{int(dose)}", raw_dir),
                (f"core_v{v}_coda_compat_dose{int(dose)}", cand_dir),
                (f"core_v{v}_random_dose{int(dose)}", rand_dir),
            ):
                def _ef(st, bk, _dir=direction):
                    out = st.clone()
                    out[0, -1] = calibrated(st[0, -1], _dir, target_dose=dose)
                    return out
                tr_e = model.forward_with_trace(x_rec, edit_visit=v, edit_fn=_ef)
                record(tag, tr_e["logits"][0, -1])

            # Full last-token state swap vs full sequence state swap at core visit v
            def _swap_last(st, bk, _dh=tr_don["captured_states"][v][0, -1]):
                out = st.clone()
                out[0, -1] = _dh
                return out
            tr_sl = model.forward_with_trace(x_rec, edit_visit=v, edit_fn=_swap_last)
            record(f"core_v{v}_full_last_token_swap", tr_sl["logits"][0, -1])

        # 3. Coda entry (visit 42 = layer 18) decomposition: state-only vs bank-only vs state+bank!
        don_st42 = tr_don["captured_states"][42]
        don_bk42 = tr_don["captured_banks"][42]
        # 3a. Last-token state only at coda entry (recipient bank untouched)
        def _swap42_last(st, bk):
            out = st.clone()
            out[0, -1] = don_st42[0, -1]
            return out
        record("coda_entry_v42_last_state_only", model.forward_with_trace(x_rec, edit_visit=42, edit_fn=_swap42_last)["logits"][0, -1])
        # 3b. Full-sequence state only at coda entry (recipient bank untouched)
        record("coda_entry_v42_full_state_no_bank", model.forward_with_trace(x_rec, edit_state_at_visit={42: don_st42})["logits"][0, -1])
        # 3c. Bank ONLY at coda entry (recipient state untouched)
        record("coda_entry_v42_bank_only_no_state", model.forward_with_trace(x_rec, edit_bank_at_visit={42: don_bk42})["logits"][0, -1])
        # 3d. Full compatible state + bank swap at coda entry (positive control!)
        record(
            "coda_entry_v42_full_state_plus_bank",
            model.forward_with_trace(x_rec, edit_state_at_visit={42: don_st42}, edit_bank_at_visit={42: don_bk42})["logits"][0, -1],
        )

        # 4. Within-coda localization across visits 42..47 (layers 18..23): last-token state vs state+bank
        for cv in coda_visits:
            don_st = tr_don["captured_states"][cv]
            don_bk = tr_don["captured_banks"][cv]
            def _sw_last_cv(st, bk, _dh=don_st[0, -1]):
                out = st.clone()
                out[0, -1] = _dh
                return out
            record(f"within_coda_v{cv}_last_state_only", model.forward_with_trace(x_rec, edit_visit=cv, edit_fn=_sw_last_cv)["logits"][0, -1])
            record(
                f"within_coda_v{cv}_full_state_plus_bank",
                model.forward_with_trace(x_rec, edit_state_at_visit={cv: don_st}, edit_bank_at_visit={cv: don_bk})["logits"][0, -1],
            )

        # 5. Unrelated behavior preservation: apply locked-visit candidate & random patches on QUERY_ECHO_START!
        x_echo_rec = torch.tensor([encode_root_case(root["family"], root["structure"], rec_c["start"], TOK_QUERY_ECHO_START)],
                                  dtype=torch.long, device=dev)
        tr_echo_clean = model.forward_with_trace(x_echo_rec, capture_visits=(locked_visit,))
        echo_clean_lp = tr_echo_clean["logits"][0, -1].float().log_softmax(-1)
        echo_clean_ok = int(int(echo_clean_lp.argmax()) == int(rec_c["start"]))

        # Apply the SAME candidate direction from the task forward (dose=1.0) to the unrelated echo prompt
        d_h_l = tr_don["captured_states"][locked_visit][0, -1].float()
        r_h_l = tr_rec["captured_states"][locked_visit][0, -1].float()
        cand_art_l = arts[f"v{locked_visit}_coda_compatible_translator"]
        Ll, Rl = cand_art_l["L"].to(dev), cand_art_l["R"].to(dev)
        rms_dl = d_h_l.square().mean().clamp_min(1e-12).sqrt()
        rms_rl = r_h_l.square().mean().clamp_min(1e-12).sqrt()
        c_dir_l = rms_dl * (d_h_l / rms_dl + ((d_h_l / rms_dl) @ Ll) @ Rl) - rms_rl * (r_h_l / rms_rl + ((r_h_l / rms_rl) @ Ll) @ Rl)
        r_dir_l = torch.from_numpy(rng.normal(size=d_h_l.shape).astype(np.float32)).to(dev)

        def _ef_c(st, bk):
            out = st.clone()
            out[0, -1] = calibrated(st[0, -1], c_dir_l, target_dose=dose)
            return out

        def _ef_r(st, bk):
            out = st.clone()
            out[0, -1] = calibrated(st[0, -1], r_dir_l, target_dose=dose)
            return out

        tr_echo_cand = model.forward_with_trace(x_echo_rec, edit_visit=locked_visit, edit_fn=_ef_c)
        tr_echo_rand = model.forward_with_trace(x_echo_rec, edit_visit=locked_visit, edit_fn=_ef_r)
        lp_ec = tr_echo_cand["logits"][0, -1].float().log_softmax(-1)
        lp_er = tr_echo_rand["logits"][0, -1].float().log_softmax(-1)
        unrelated_records.append(
            {
                "root_id": rid,
                "clean_echo_ok": echo_clean_ok,
                "cand_echo_ok": int(int(lp_ec.argmax()) == int(rec_c["start"])),
                "rand_echo_ok": int(int(lp_er.argmax()) == int(rec_c["start"])),
                "cand_echo_tv": float(0.5 * (lp_ec.exp() - echo_clean_lp.exp()).abs().sum().item()),
                "rand_echo_tv": float(0.5 * (lp_er.exp() - echo_clean_lp.exp()).abs().sum().item()),
            }
        )

    summary_arms = {}
    for arm, rows in sorted(arms_metrics.items()):
        qual = [r for r in rows if r["clean_ok"] and r["donor_ok"]]
        summary_arms[arm] = {
            "n_roots": len(rows),
            "n_qualified_clean_and_donor": len(qual),
            "donor_final_recovery_all": summarize([r["donor_final_hit"] for r in rows]),
            "donor_final_recovery_qualified": summarize([r["donor_final_hit"] for r in qual]) if qual else None,
            "recip_final_kept_all": summarize([r["recip_final_kept"] for r in rows]),
            "mean_donor_final_logp": float(np.mean([r["donor_final_logp"] for r in rows])),
            "mean_final_tv_vs_clean": float(np.mean([r["final_tv_vs_clean"] for r in rows])),
        }

    unrel_summary = {
        "n_roots": len(unrelated_records),
        "clean_echo_acc": float(np.mean([r["clean_echo_ok"] for r in unrelated_records])),
        "candidate_patch_echo_acc": float(np.mean([r["cand_echo_ok"] for r in unrelated_records])),
        "random_patch_echo_acc": float(np.mean([r["rand_echo_ok"] for r in unrelated_records])),
        "candidate_minus_clean_echo": summarize([r["cand_echo_ok"] - r["clean_echo_ok"] for r in unrelated_records]),
        "mean_candidate_echo_tv": float(np.mean([r["cand_echo_tv"] for r in unrelated_records])),
        "mean_random_echo_tv": float(np.mean([r["rand_echo_tv"] for r in unrelated_records])),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "evidence_class": "trained_mini_inkling_topology_control",
        "scope": "coda-interface localization (core vs state-only vs bank-only vs state+bank vs within-coda) and unrelated behavior preservation",
        "public_sha256": digest(pub),
        "locked_visit": locked_visit,
        "dose": dose,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "arms": summary_arms,
        "unrelated_behavior_preservation": unrel_summary,
        "confirmation_authorized": False,
    }
    out_path = out_dir / "coda_localization.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} in {report['elapsed_seconds']}s", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--locked-visit", type=int, choices=CORE_VISITS, default=41)
    p.add_argument("--dose", type=float, default=1.0)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    run_localization(args.ckpt, args.artifacts, args.public, args.oracle, args.out,
                     args.locked_visit, args.dose, args.device)


if __name__ == "__main__":
    main()
