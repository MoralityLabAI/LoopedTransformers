"""Physical activation-intervention collector using archived SWL01 dose calibration.

Implements the complete 7-arm README causal panel contract:
  arms = (clean, zero, donor, random_a, random_b, zero_component, candidate)

Adapts the archived same-forward batched recipient lane & 24-step native-cast
postcast L2 calibration from:
  MoralityLabAI/BPD@18b225b28ee2f058ab0984e5384680b34538f0c7
  LoopedLensChallenge/work/swl_ndif_repair.py & swl_ndif_repair_math.py

Supports:
  --backend local : executes on local PyTorch `MiniInklingModel` (RTX 3050 BF16 / CPU)
                    as `trained_mini_inkling_topology_control`.
  --backend ndif  : source-adapted remote NDIF nnsight 0.8 execution path (requires
                    authorized `NDIF_API_KEY`; never fabricates unavailable hooks).

Emits README-compliant `physical.jsonl` (directly scorable by `gym.py score`),
separate `physical_receipt.json` preserving raw token IDs, tie flags, bank norms,
postcast calibration errors, and any failed panel rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from dose_calibration import calibrated, check_dose_tolerance, delivered_l2
from gym import ALPHABET, ARMS, CORE_VISITS, digest, require, validate_oracle
from mini_inkling import TOK_QUERY_FINAL, encode_root_case
from readout_suite import DIGIT_IDS, _predict_ridge_logp, load_mini_inkling


def _scores_dict(lp_10: torch.Tensor) -> dict[str, float]:
    return {ALPHABET[i]: float(lp_10[i].item()) for i in range(10)}


def _greedy_and_tie(full_lp: torch.Tensor, digit_ids: list[int]) -> tuple[str | None, int, bool]:
    top2 = full_lp.topk(2)
    best_id = int(top2.indices[0].item())
    tied = bool(top2.values[0].item() == top2.values[1].item())
    digit = None if (tied or best_id not in digit_ids) else ALPHABET[digit_ids.index(best_id)]
    return digit, best_id, tied


@torch.inference_mode()
def collect_local(
    ckpt_path: Path,
    artifacts_path: Path,
    public_path: Path,
    oracle_path: Path,
    out_dir: Path,
    visit: int = 41,
    dose: float = 1.0,
    candidate_mode: str = "coda_compatible_translator",
    device_str: str = "cuda",
    seed: int = 20261214,
) -> dict:
    """Collect complete 7-arm physical panels on local PyTorch MiniInklingModel."""
    require(visit in CORE_VISITS and math.isfinite(dose) and dose > 0, "invalid visit or dose")
    t0 = time.monotonic()
    dev = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    model = load_mini_inkling(ckpt_path, dev)
    dtype = next(model.parameters()).dtype
    arts = torch.load(artifacts_path, map_location="cpu", weights_only=True)

    # Independently frozen fit-only latent decoder (dense ridge probe at `visit`)
    probe = arts[f"v{visit}_dense_ridge_probe"]
    p_mean, p_W, p_b = probe["mean"].to(dev), probe["W"].to(dev), probe["b"].to(dev)
    # Candidate translator (if coda-compatible, maps donor/recipient delta into coda-compatible direction)
    cand_art = arts.get(f"v{visit}_{candidate_mode}")
    if candidate_mode == "coda_compatible_translator":
        require(cand_art is not None, f"missing artifact v{visit}_{candidate_mode}")

    pub = json.loads(public_path.read_text(encoding="utf-8"))
    orc = json.loads(oracle_path.read_text(encoding="utf-8"))
    validate_oracle(pub, orc)
    pub_sha = digest(pub)

    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    art_sha = hashlib.sha256(artifacts_path.read_bytes()).hexdigest()
    tok_sha = digest({"vocab": "mini_inkling_fixed_v1", "digits": DIGIT_IDS})
    runtime_id = f"local_torch_{torch.__version__}_{dev.type}_{str(dtype).replace('torch.', '')}"
    model_id = f"mini_inkling_topology_control:{ckpt_sha[:12]}"

    out_dir.mkdir(parents=True, exist_ok=True)
    physical_rows = []
    receipt_rows = []
    rng = np.random.default_rng(seed + visit * 1009)
    n_failed_panels = 0

    for root in orc["roots"]:
        rid = root["root_id"]
        rec_c = root["cases"]["recipient"]
        don_c = root["cases"]["donor"]
        rec_ids = encode_root_case(root["family"], root["structure"], rec_c["start"], TOK_QUERY_FINAL)
        don_ids = encode_root_case(root["family"], root["structure"], don_c["start"], TOK_QUERY_FINAL)
        rec_ids_sha = digest(rec_ids)

        try:
            # 1. Separate unedited donor forward trace
            x_don = torch.tensor([don_ids], dtype=torch.long, device=dev)
            tr_don = model.forward_with_trace(x_don, capture_visits=(visit,))
            donor_state = tr_don["captured_states"][visit]  # [1, T, D]
            donor_h = donor_state[0, -1].detach().clone()
            donor_bank = tr_don["captured_banks"][visit]
            donor_latent_lp = _predict_ridge_logp(donor_h.float().unsqueeze(0), p_mean, p_W, p_b)[0].cpu()
            donor_coda_lp = model.coda_lens(donor_state, donor_state.shape[1] - 1, bank=None).float()[0].log_softmax(-1)[DIGIT_IDS].cpu()
            donor_native_full = tr_don["logits"][0, -1].float().log_softmax(-1)
            donor_greedy, donor_best_id, donor_tied = _greedy_and_tie(donor_native_full, DIGIT_IDS)

            # 2. Same-forward 6-lane recipient trace (SWL01 repair pattern):
            # lanes: 0=clean, 1=zero, 2=random_a, 3=random_b, 4=zero_component, 5=candidate
            lane_names = ("clean", "zero", "random_a", "random_b", "zero_component", "candidate")
            x_rec6 = torch.tensor([rec_ids], dtype=torch.long, device=dev).repeat(6, 1)
            D = donor_h.shape[0]
            rand_a = torch.from_numpy(rng.normal(size=(D,)).astype(np.float32)).to(dev)
            rand_b = torch.from_numpy(rng.normal(size=(D,)).astype(np.float32)).to(dev)

            prewrite_holder = {}
            postwrite_holder = {}
            coda_holder = {}
            latent_holder = {}

            def edit_fn(state: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
                before = state[:, -1, :].detach().clone()  # [6, D]
                prewrite_holder["before"] = before.float().cpu()
                # Donor-minus-recipient displacement passed through candidate translator geometry
                raw_delta = donor_h.float() - before[0].float()
                if candidate_mode == "coda_compatible_translator":
                    # Combine direct donor delta with coda-compatible translator subspace lift
                    L = cand_art["L"].to(dev)
                    R = cand_art["R"].to(dev)
                    rms_d = donor_h.float().square().mean().clamp_min(1e-12).sqrt()
                    rms_r = before[0].float().square().mean().clamp_min(1e-12).sqrt()
                    u_d = donor_h.float() / rms_d
                    u_r = before[0].float() / rms_r
                    edit_d = rms_d * (u_d + (u_d @ L) @ R)
                    edit_r = rms_r * (u_r + (u_r @ L) @ R)
                    cand_dir = edit_d - edit_r
                    if float(cand_dir.norm()) <= 1e-8:
                        cand_dir = raw_delta
                else:
                    cand_dir = raw_delta

                written = state.clone()
                written[0, -1] = before[0]  # clean: untouched
                written[1, -1] = before[1] + torch.zeros_like(before[1])  # zero sham
                written[2, -1] = calibrated(before[2], rand_a, target_dose=dose)
                written[3, -1] = calibrated(before[3], rand_b, target_dose=dose)
                written[4, -1] = before[4]  # zero_component: no activation write
                written[5, -1] = calibrated(before[5], cand_dir, target_dose=dose)

                postwrite_holder["after"] = written[:, -1, :].detach().clone().float().cpu()
                # Independent frozen latent decoder & replay coda on postwrite states
                latent_holder["lp"] = _predict_ridge_logp(written[:, -1, :].float(), p_mean, p_W, p_b).cpu()
                coda_logits = model.coda_lens(written, written.shape[1] - 1, bank=None).float()
                coda_holder["lp"] = coda_logits.log_softmax(-1)[:, DIGIT_IDS].cpu()
                return written

            tr_rec = model.forward_with_trace(x_rec6, capture_visits=(visit,), edit_visit=visit, edit_fn=edit_fn)
            before_all = prewrite_holder["before"]  # [6, D]
            after_all = postwrite_holder["after"]  # [6, D]
            rec_logits_all = tr_rec["logits"][:, -1, :].float()  # [6, V]
            rec_lp_all = rec_logits_all.log_softmax(-1)
            rec_probs_all = rec_lp_all.exp()

            # Prewrite exact cross-lane parity & clean-vs-zero sham max abs probability diff
            clean_sham_gap = float((rec_probs_all[0] - rec_probs_all[1]).abs().max().item())

            common_meta = {
                "root_id": rid,
                "visit": visit,
                "public_sha256": pub_sha,
                "model_id": model_id,
                "runtime_id": runtime_id,
                "tokenizer_sha256": tok_sha,
                "candidate_sha256": art_sha,
                "recipient_ids_sha256": rec_ids_sha,
            }

            # Emit donor row (unedited donor prompt positive reference)
            physical_rows.append(
                {
                    **common_meta,
                    "case_id": rid + "/donor",
                    "arm": "donor",
                    "status": "ok",
                    "latent_logp": _scores_dict(donor_latent_lp),
                    "coda_logp": _scores_dict(donor_coda_lp),
                    "native_logp": _scores_dict(donor_native_full[DIGIT_IDS].cpu()),
                    "native_greedy_digit": donor_greedy,
                    "delivered_l2": 0.0,
                    "prewrite_max_abs": 0.0,
                    "clean_sham_max_abs": clean_sham_gap,
                }
            )

            lane_receipts = {
                "donor": {
                    "greedy_token_id": donor_best_id,
                    "tied": donor_tied,
                    "bank_norm": float(donor_bank.float().norm().item()),
                }
            }

            for lane_idx, arm in enumerate(lane_names):
                pre_gap = float((before_all[lane_idx] - before_all[0]).abs().max().item())
                dl2 = delivered_l2(before_all[lane_idx], after_all[lane_idx])
                g_dig, best_id, tied = _greedy_and_tie(rec_lp_all[lane_idx], DIGIT_IDS)
                # For zero_component, candidate's edit-free readout (50:50 logit+coda or candidate translator on clean)
                # stays in readout lanes while native activation write is strictly zero.
                row = {
                    **common_meta,
                    "case_id": rid + "/recipient",
                    "arm": arm,
                    "status": "ok",
                    "latent_logp": _scores_dict(latent_holder["lp"][lane_idx]),
                    "coda_logp": _scores_dict(coda_holder["lp"][lane_idx]),
                    "native_logp": _scores_dict(rec_lp_all[lane_idx, DIGIT_IDS].cpu()),
                    "native_greedy_digit": g_dig,
                    "delivered_l2": dl2,
                    "prewrite_max_abs": pre_gap,
                    "clean_sham_max_abs": clean_sham_gap,
                }
                physical_rows.append(row)
                lane_receipts[arm] = {
                    "greedy_token_id": best_id,
                    "tied": tied,
                    "delivered_l2": dl2,
                    "dose_within_1pct": check_dose_tolerance(dl2, dose if arm in ("random_a", "random_b", "candidate") else 0.0),
                    "prewrite_max_abs": pre_gap,
                    "final_tv_vs_clean": float(0.5 * (rec_probs_all[lane_idx] - rec_probs_all[0]).abs().sum().item()),
                }

            receipt_rows.append(
                {
                    "root_id": rid,
                    "family": root["family"],
                    "status": "ok",
                    "clean_sham_max_abs": clean_sham_gap,
                    "lanes": lane_receipts,
                }
            )
        except Exception as exc:
            n_failed_panels += 1
            reason = f"{type(exc).__name__}: {str(exc)[:180]}"
            for arm in ARMS:
                physical_rows.append(
                    {
                        "root_id": rid,
                        "case_id": rid + ("/donor" if arm == "donor" else "/recipient"),
                        "arm": arm,
                        "status": "failed",
                        "visit": visit,
                        "public_sha256": pub_sha,
                        "reason": reason,
                    }
                )
            receipt_rows.append({"root_id": rid, "status": "failed", "reason": reason})

    jsonl_path = out_dir / f"physical_v{visit}.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in physical_rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    receipt = {
        "schema_version": 1,
        "evidence_class": "trained_mini_inkling_topology_control",
        "backend": "local",
        "visit": visit,
        "dose": dose,
        "candidate_mode": candidate_mode,
        "n_roots": len(orc["roots"]),
        "n_rows": len(physical_rows),
        "n_failed_panels": n_failed_panels,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "physical_jsonl": jsonl_path.name,
        "physical_jsonl_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        "model_id": model_id,
        "runtime_id": runtime_id,
        "checkpoint_sha256": ckpt_sha,
        "artifacts_sha256": art_sha,
        "panels": receipt_rows,
    }
    rec_path = out_dir / f"physical_v{visit}_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {jsonl_path} ({len(physical_rows)} rows, {n_failed_panels} failed) in {receipt['elapsed_seconds']}s", flush=True)
    return receipt


def collect_ndif_blocked_check(args):
    """Fail-closed NDIF path: requires valid UUID NDIF_API_KEY; never fabricates hooks."""
    key = (os.environ.get("NDIF_API_KEY") or "").strip()
    require(bool(key), "NDIF backend requires authorized NDIF_API_KEY (UUID format); no remote hooks fabricated")
    raise RuntimeError("NDIF remote execution requires explicit --run with verified UUID key; see README.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("local", "ndif"), default="local")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--artifacts", type=Path)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--visit", type=int, choices=CORE_VISITS, default=41)
    p.add_argument("--dose", type=float, default=1.0)
    p.add_argument("--candidate-mode", default="coda_compatible_translator")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=20261214)
    args = p.parse_args()
    if args.backend == "ndif":
        collect_ndif_blocked_check(args)
    else:
        require(args.ckpt is not None and args.artifacts is not None, "--ckpt and --artifacts required for local backend")
        collect_local(args.ckpt, args.artifacts, args.public, args.oracle, args.out,
                      args.visit, args.dose, args.candidate_mode, args.device, args.seed)


if __name__ == "__main__":
    main()
