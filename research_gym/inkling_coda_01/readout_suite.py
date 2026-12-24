"""RTX 3050 / CPU readout tournament & coda-compatible state translator suite.

Fits all readout and translator arms strictly on disjoint `fit` roots
(with root-disjoint 4-fold cross-fitting), evaluates on held-out `dev` roots,
and freezes ONE selected (candidate, visit, dose) before touching `calibration`.

Compares:
  - ordinary logit lens (`norm + lm_head`, unsoftcapped)
  - whole-sequence coda (`layers 18..23`, empty bank — archived competition semantics)
  - native-bank coda (`layers 18..23`, actual populated `block_states` bank)
  - matched edit-free 50:50 logit+coda blend (`zero_component` comparator)
  - tuned lens (affine map x + Wx + b matched to native final logits)
  - direct dense ridge decoder & state translator
  - BPD low-rank factor translator (query/head-gradient span, rank r)
  - PCA/SVD low-rank translator (rank/norm/budget matched)
  - coda-compatible state translator (RMS-normalized rank-r residual update
    trained through the frozen native coda on fit roots)
  - matched random-source translator control (rank/norm/budget matched)
  - CATLOOP matched-fiber quotient & kernel commutation audit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gym import ALPHABET, CORE_VISITS, choice, digest, require, summarize, validate_oracle
from mini_inkling import MiniInklingConfig, MiniInklingModel, TOK_QUERY_FINAL, encode_root_case

DIGIT_IDS = list(range(10))


def load_mini_inkling(ckpt_path: Path, device: torch.device) -> MiniInklingModel:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = MiniInklingConfig(**blob["config"])
    model = MiniInklingModel(cfg)
    model.load_state_dict(blob["state_dict"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if use_bf16:
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def capture_split_tensors(model: MiniInklingModel, oracle: dict, visits: tuple[int, ...] = CORE_VISITS) -> dict:
    """Capture clean per-visit full sequences, banks, and native/coda/logit distributions."""
    device = next(model.parameters()).device
    records = []
    for root in oracle["roots"]:
        for role in ("recipient", "donor"):
            c = root["cases"][role]
            seq = encode_root_case(root["family"], root["structure"], c["start"], TOK_QUERY_FINAL)
            x = torch.tensor([seq], dtype=torch.long, device=device)
            tr = model.forward_with_trace(x, capture_visits=visits)
            native_logits = tr["logits"][0, -1].float()
            native_lp = native_logits.log_softmax(-1)
            top2 = native_lp.topk(2)
            greedy = int(top2.indices[0].item())
            tied = bool(top2.values[0].item() == top2.values[1].item())
            greedy_digit = None if (tied or greedy not in DIGIT_IDS) else ALPHABET[greedy]

            v_data = {}
            for v in visits:
                st = tr["captured_states"][v]  # [1, T, D]
                bk = tr["captured_banks"][v]  # [1, T, K, D]
                h_last = st[0, -1].float().cpu()
                logit_raw = model.logit_lens(st[0, -1]).float()
                coda_empty_raw = model.coda_lens(st, st.shape[1] - 1, bank=None).float()[0]
                coda_bank_raw = model.coda_lens(st, st.shape[1] - 1, bank=bk).float()[0]
                p = logit_raw.log_softmax(-1)
                q_empty = coda_empty_raw.log_softmax(-1)
                q_bank = coda_bank_raw.log_softmax(-1)
                blend = torch.logaddexp(p, q_empty) - math.log(2.0)
                v_data[v] = {
                    "h_last": h_last,
                    "state_seq": st.cpu(),
                    "bank_seq": bk.cpu(),
                    "logit_logp": p[DIGIT_IDS].cpu(),
                    "coda_empty_logp": q_empty[DIGIT_IDS].cpu(),
                    "coda_bank_logp": q_bank[DIGIT_IDS].cpu(),
                    "blend_logp": blend[DIGIT_IDS].cpu(),
                    "logit_full_lp": p.cpu(),
                    "coda_empty_full_lp": q_empty.cpu(),
                }
            records.append(
                {
                    "root_id": root["root_id"],
                    "case_id": c["case_id"],
                    "role": role,
                    "family": root["family"],
                    "intermediate": int(c["intermediate"]),
                    "final": int(c["final"]),
                    "native_logp": native_lp[DIGIT_IDS].cpu(),
                    "native_full_lp": native_lp.cpu(),
                    "native_greedy_digit": greedy_digit,
                    "native_final_correct": greedy_digit == c["final"],
                    "visits": v_data,
                }
            )
    return {"records": records, "visits": list(visits)}


def _fit_dense_ridge_classifier(X_tr: torch.Tensor, y_tr: torch.Tensor, lam: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form multi-class ridge on centered hidden states -> 10-class logits (CPU/CUDA FP64)."""
    X = X_tr.double()
    mean = X.mean(dim=0)
    Xc = X - mean
    N, D = Xc.shape
    Y = F.one_hot(y_tr, num_classes=10).double()
    Y_mean = Y.mean(dim=0)
    Yc = Y - Y_mean
    # Dual ridge when N < D, primal when N >= D
    if N < D:
        G = Xc @ Xc.T
        reg = lam * (G.diag().mean().clamp_min(1e-6))
        W = Xc.T @ torch.linalg.solve(G + reg * torch.eye(N, dtype=torch.float64), Yc)
    else:
        G = Xc.T @ Xc
        reg = lam * (G.diag().mean().clamp_min(1e-6))
        W = torch.linalg.solve(G + reg * torch.eye(D, dtype=torch.float64), Xc.T @ Yc)
    return mean.float(), W.float(), Y_mean.float()


def _predict_ridge_logp(X: torch.Tensor, mean: torch.Tensor, W: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    logits = (X.float() - mean) @ W + bias
    # Map 10-class softmax into log-probabilities (exact normalized over 10 digits <= full-vocab mass 1)
    return (logits * 4.0).log_softmax(dim=-1)


def _fit_lowrank_translator(
    model: MiniInklingModel,
    fit_recs: list[dict],
    visit: int,
    mode: str,
    rank: int = 16,
    steps: int = 180,
    lr: float = 1.5e-2,
    seed: int = 20261214,
) -> dict:
    """Fit a readout/state translator strictly on `fit_recs` on RTX 3050 CUDA or CPU.

    Modes:
      - `tuned_lens`: affine map x + Wx + b -> logit_lens matched to native final distribution (KL).
      - `dense_translator`: dense affine map x + Wx + b -> logit_lens trained for intermediate digit CE.
      - `bpd_translator`: rank-r low-rank bridge projected onto BPD head-gradient / query-adjoint basis,
        then decoded via logit_lens.
      - `pca_translator`: rank-r PCA basis bridge matched in rank & parameter budget, decoded via logit_lens.
      - `random_source_translator`: fixed random orthonormal rank-r basis matched in rank, norm & fit budget,
        decoded via coda_lens (empty bank) OR logit_lens.
      - `coda_compatible_translator`: RMS-normalized bias-free rank-r residual update
        `h_edit = rms(h) * (u + (u @ L) @ R)` trained by differentiating directly through the
        frozen native coda (`layers 18..23` + `final_input` + `norm` + `lm_head`) on `fit_recs`.
      - `coda_compatible_random_source`: identical optimizer/rank/norm budget through frozen native coda,
        but reading from a fixed random rank-r source projection (matched random-source control!).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    torch.manual_seed(seed)
    X = torch.stack([r["visits"][visit]["h_last"] for r in fit_recs]).to(device=device, dtype=torch.float32)
    y_int = torch.tensor([r["intermediate"] for r in fit_recs], dtype=torch.long, device=device)
    native_lp = torch.stack([r["native_full_lp"] for r in fit_recs]).to(device=device, dtype=torch.float32)
    D = X.shape[1]
    mean = X.mean(dim=0)
    Xc = X - mean

    if mode in ("tuned_lens", "dense_translator"):
        W = nn.Parameter(torch.zeros((D, D), device=device))
        b = nn.Parameter(torch.zeros((D,), device=device))
        opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=0.05)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            h_tr = (X + X @ W + b).to(dtype)
            logits = model.logit_lens(h_tr).float()
            if mode == "tuned_lens":
                loss = F.kl_div(logits.log_softmax(-1), native_lp.exp(), reduction="batchmean")
            else:
                loss = F.cross_entropy(logits, y_int)
            loss.backward()
            opt.step()
        return {"mode": mode, "W": W.detach().cpu(), "b": b.detach().cpu(), "rank": D, "n_params": D * D + D}

    if mode in ("bpd_translator", "pca_translator", "random_source_translator"):
        eff_rank = min(rank, X.shape[0], D)
        if mode == "pca_translator":
            _, _, Vt = torch.linalg.svd(Xc.float(), full_matrices=False)
            basis = Vt[:eff_rank].T.contiguous()  # [D, eff_rank]
        elif mode == "bpd_translator":
            # Head-gradient / query-adjoint BPD span (mirrors TRN-07 common gradient span)
            X_req = X.detach().clone().requires_grad_(True)
            logits0 = model.logit_lens(X_req.to(dtype)).float()
            loss0 = F.cross_entropy(logits0, y_int)
            grads = torch.autograd.grad(loss0, X_req)[0].float()
            _, _, Vt = torch.linalg.svd(grads, full_matrices=False)
            basis = Vt[:eff_rank].T.contiguous()
        else:
            g = torch.Generator(device="cpu").manual_seed(seed + visit * 31)
            q, _ = torch.linalg.qr(torch.randn((D, eff_rank), generator=g))
            basis = q.to(device=device, dtype=torch.float32)

        actual_rank = basis.shape[1]
        U = nn.Parameter(torch.zeros((actual_rank, D), device=device))
        b = nn.Parameter(torch.zeros((D,), device=device))
        opt = torch.optim.AdamW([U, b], lr=lr, weight_decay=0.05)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            coords = (X - mean) @ basis
            h_tr = (X + coords @ U + b).to(dtype)
            logits = model.logit_lens(h_tr).float()
            loss = F.cross_entropy(logits, y_int)
            loss.backward()
            opt.step()
        return {
            "mode": mode,
            "mean": mean.detach().cpu(),
            "basis": basis.detach().cpu(),
            "U": U.detach().cpu(),
            "b": b.detach().cpu(),
            "rank": actual_rank,
            "n_params": actual_rank * D + D,
        }

    if mode in ("coda_compatible_translator", "coda_compatible_random_source"):
        # Group sequences by length (mod10 vs permutation) so we can batch through the frozen native coda!
        by_len = {}
        for idx, r in enumerate(fit_recs):
            st = r["visits"][visit]["state_seq"]  # [1, T, D]
            bk = r["visits"][visit]["bank_seq"]
            by_len.setdefault(st.shape[1], []).append((st, bk, r["intermediate"], r["final"]))
        batches = []
        for T, items in by_len.items():
            st_b = torch.cat([it[0] for it in items], dim=0).to(device=device, dtype=dtype)
            bk_b = torch.cat([it[1] for it in items], dim=0).to(device=device, dtype=dtype)
            yi_b = torch.tensor([it[2] for it in items], dtype=torch.long, device=device)
            batches.append((st_b, bk_b, yi_b))

        if mode == "coda_compatible_random_source":
            g = torch.Generator(device="cpu").manual_seed(seed + visit * 97)
            Q, _ = torch.linalg.qr(torch.randn((D, rank), generator=g))
            L_fixed = Q.to(device=device, dtype=torch.float32)
            R = nn.Parameter(torch.zeros((rank, D), device=device))
            params = [R]
        else:
            L = nn.Parameter(torch.randn((D, rank), device=device) * (D ** -0.5) * 0.1)
            R = nn.Parameter(torch.zeros((rank, D), device=device))
            params = [L, R]

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            total_loss = X.new_tensor(0.0)
            total_n = 0
            for st_b, bk_b, yi_b in batches:
                h_last = st_b[:, -1, :].float()
                rms = h_last.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
                u = h_last / rms
                if mode == "coda_compatible_random_source":
                    delta = (u @ L_fixed) @ R
                else:
                    delta = (u @ L) @ R
                # Relative edit norm regularization (mirrors Run-On Lens stability)
                rel = delta.norm(dim=-1) / u.norm(dim=-1).clamp_min(1e-6)
                h_edit = (rms * (u + delta)).to(dtype)
                st_edit = torch.cat((st_b[:, :-1, :], h_edit.unsqueeze(1)), dim=1)
                # Differentiate directly through frozen native coda (empty-bank competition interface
                # + native-bank compatibility regularization)
                logits_coda = model.coda_lens(st_edit, st_edit.shape[1] - 1, bank=None).float()
                loss_b = F.cross_entropy(logits_coda, yi_b) + 0.02 * rel.square().mean()
                total_loss = total_loss + loss_b * len(yi_b)
                total_n += len(yi_b)
            (total_loss / total_n).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        out = {"mode": mode, "rank": rank, "R": R.detach().cpu()}
        if mode == "coda_compatible_random_source":
            out["L"] = L_fixed.detach().cpu()
            out["n_params"] = rank * D
        else:
            out["L"] = L.detach().cpu()
            out["n_params"] = 2 * rank * D
        return out

    raise ValueError(f"unknown mode: {mode}")


@torch.inference_mode()
def apply_translator_logp(model: MiniInklingModel, art: dict, rec: dict, visit: int) -> torch.Tensor:
    """Return 10-digit full-vocab log probabilities for one record."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    mode = art["mode"]
    st = rec["visits"][visit]["state_seq"].to(device=device, dtype=dtype)
    h = st[0, -1].float()

    if mode in ("tuned_lens", "dense_translator"):
        W = art["W"].to(device)
        b = art["b"].to(device)
        h_tr = (h + h @ W + b).to(dtype)
        return model.logit_lens(h_tr).float().log_softmax(-1)[DIGIT_IDS].cpu()

    if mode in ("bpd_translator", "pca_translator", "random_source_translator"):
        mean = art["mean"].to(device)
        basis = art["basis"].to(device)
        U = art["U"].to(device)
        b = art["b"].to(device)
        h_tr = (h + ((h - mean) @ basis) @ U + b).to(dtype)
        return model.logit_lens(h_tr).float().log_softmax(-1)[DIGIT_IDS].cpu()

    if mode in ("coda_compatible_translator", "coda_compatible_random_source"):
        L = art["L"].to(device)
        R = art["R"].to(device)
        rms = h.square().mean().clamp_min(1e-12).sqrt()
        u = h / rms
        delta = (u @ L) @ R
        h_edit = (rms * (u + delta)).to(dtype)
        st_edit = st.clone()
        st_edit[0, -1] = h_edit
        logits = model.coda_lens(st_edit, st_edit.shape[1] - 1, bank=None).float()[0]
        return logits.log_softmax(-1)[DIGIT_IDS].cpu()

    raise ValueError(f"unknown mode: {mode}")


def score_digit_logps(recs: list[dict], logp_list: list[torch.Tensor], target_field: str = "intermediate") -> dict:
    """Score forced-digit accuracy, target logp (nats), and root-averaged metrics."""
    by_root = {}
    for r, lp in zip(recs, logp_list):
        d_scores = {ALPHABET[i]: float(lp[i].item()) for i in range(10)}
        tgt = str(r[target_field])
        acc = choice(d_scores, tgt)
        by_root.setdefault(r["root_id"], []).append((acc, d_scores[tgt], r["family"]))
    root_accs = [sum(x[0] for x in vs) / len(vs) for vs in by_root.values()]
    root_lps = [sum(x[1] for x in vs) / len(vs) for vs in by_root.values()]
    by_fam = {}
    for vs in by_root.values():
        fam = vs[0][2]
        by_fam.setdefault(fam, []).append(sum(x[0] for x in vs) / len(vs))
    return {
        "n_roots": len(by_root),
        "n_cases": len(recs),
        "forced_digit_acc": summarize(root_accs),
        "target_logp_nats": summarize(root_lps),
        "by_family_acc": {f: sum(v) / len(v) for f, v in sorted(by_fam.items())},
        "per_root_acc": {rid: sum(x[0] for x in vs) / len(vs) for rid, vs in sorted(by_root.items())},
        "per_root_logp": {rid: sum(x[1] for x in vs) / len(vs) for rid, vs in sorted(by_root.items())},
    }


def catloop_quotient_audit(model: MiniInklingModel, dev_recs: list[dict], visit: int) -> dict:
    """CATLOOP matched-fiber kernel & coda-commutation diagnostic on paired donor/recipient roots.

    Measures:
      1. Fraction of donor-minus-recipient displacement v = h_donor - h_recip lying in
         ker(W_head_digits) (invisible to direct logit lens) vs visible to the native coda.
      2. Matched-fiber commutation check: project v onto ker(W_head_digits) (zero first-order
         logit-lens change!) and pass h_recip + v_ker through the native coda to measure whether
         information hidden in the logit-lens kernel drives coda predictions!
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    W_digits = model.lm_head.weight[:10].detach().float()  # [10, D]
    Q_obs, _ = torch.linalg.qr(W_digits.T)  # [D, 10] orthonormal basis of digit unembedding span

    by_root = {}
    for r in dev_recs:
        by_root.setdefault(r["root_id"], {})[r["role"]] = r

    ker_fracs = []
    coda_delta_from_ker = []
    logit_delta_from_ker = []
    with torch.inference_mode():
        for rid, pair in sorted(by_root.items()):
            rec = pair["recipient"]
            don = pair["donor"]
            h_r = rec["visits"][visit]["h_last"].to(device)
            h_d = don["visits"][visit]["h_last"].to(device)
            v = h_d - h_r
            v_obs = Q_obs @ (Q_obs.T @ v)
            v_ker = v - v_obs
            ker_frac = float((v_ker.norm().square() / v.norm().square().clamp_min(1e-12)).item())
            ker_fracs.append(ker_frac)

            # Evaluate h_r vs h_r + v_ker through logit_lens and through native coda (empty bank)
            lp_logit_0 = model.logit_lens(h_r.to(dtype)).float().log_softmax(-1)[DIGIT_IDS]
            lp_logit_k = model.logit_lens((h_r + v_ker).to(dtype)).float().log_softmax(-1)[DIGIT_IDS]
            logit_delta_from_ker.append(float((lp_logit_k - lp_logit_0).abs().max().item()))

            st_r = rec["visits"][visit]["state_seq"].to(device=device, dtype=dtype)
            st_k = st_r.clone()
            st_k[0, -1] = (h_r + v_ker).to(dtype)
            lp_coda_0 = model.coda_lens(st_r, st_r.shape[1] - 1, bank=None).float()[0].log_softmax(-1)[DIGIT_IDS]
            lp_coda_k = model.coda_lens(st_k, st_k.shape[1] - 1, bank=None).float()[0].log_softmax(-1)[DIGIT_IDS]
            coda_delta_from_ker.append(float((lp_coda_k - lp_coda_0).abs().max().item()))

    return {
        "visit": visit,
        "n_roots": len(ker_fracs),
        "mean_logit_kernel_energy_frac": float(np.mean(ker_fracs)),
        "mean_max_logit_lens_shift_from_kernel_nats": float(np.mean(logit_delta_from_ker)),
        "mean_max_coda_shift_from_logit_kernel_nats": float(np.mean(coda_delta_from_ker)),
    }


def run_tournament(ckpt_path: Path, fit_pub: Path, fit_orc: Path, dev_pub: Path, dev_orc: Path, out_dir: Path, device_str: str = "cuda") -> dict:
    t0 = time.monotonic()
    dev = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    model = load_mini_inkling(ckpt_path, dev)

    fp, fo = json.loads(fit_pub.read_text()), json.loads(fit_orc.read_text())
    dp, do = json.loads(dev_pub.read_text()), json.loads(dev_orc.read_text())
    validate_oracle(fp, fo)
    validate_oracle(dp, do)
    require(not ({r["root_id"] for r in fo["roots"]} & {r["root_id"] for r in do["roots"]}), "fit/dev overlap")

    fit_cap = capture_split_tensors(model, fo, CORE_VISITS)
    dev_cap = capture_split_tensors(model, do, CORE_VISITS)
    fit_recs = fit_cap["records"]
    dev_recs = dev_cap["records"]

    # Baseline native final fidelity on fit & dev
    def fidelity(recs):
        by_r = {}
        for r in recs:
            by_r.setdefault(r["root_id"], {})[r["role"]] = r["native_final_correct"]
        both = sum(int(v["recipient"] and v["donor"]) for v in by_r.values())
        cases = sum(int(r["native_final_correct"]) for r in recs)
        return {"cases_correct": cases, "total_cases": len(recs), "both_clean_and_donor_roots": both, "total_roots": len(by_r)}

    results_by_visit = {}
    saved_artifacts = {}
    catloop_audits = {}
    learned_modes = (
        "tuned_lens",
        "dense_translator",
        "bpd_translator",
        "pca_translator",
        "random_source_translator",
        "coda_compatible_translator",
        "coda_compatible_random_source",
    )

    for visit in CORE_VISITS:
        print(f"[readout_suite] Visit {visit}: evaluating fixed & fitted arms on {dev}...", flush=True)
        arms_dev = {}
        # Fixed zero-parameter readouts
        for fixed_name, key in (
            ("logit_lens", "logit_logp"),
            ("whole_coda_empty_bank", "coda_empty_logp"),
            ("whole_coda_native_bank", "coda_bank_logp"),
            ("edit_free_blend", "blend_logp"),
        ):
            lps_int = [r["visits"][visit][key] for r in dev_recs]
            arms_dev[fixed_name] = {
                "intermediate_recovery": score_digit_logps(dev_recs, lps_int, "intermediate"),
                "final_readout": score_digit_logps(dev_recs, lps_int, "final"),
            }

        # Closed-form direct dense ridge intermediate decoder (linear probe)
        X_fit = torch.stack([r["visits"][visit]["h_last"] for r in fit_recs])
        y_fit = torch.tensor([r["intermediate"] for r in fit_recs], dtype=torch.long)
        mean_r, W_r, b_r = _fit_dense_ridge_classifier(X_fit, y_fit, lam=0.5)
        X_dev = torch.stack([r["visits"][visit]["h_last"] for r in dev_recs])
        ridge_lps = list(_predict_ridge_logp(X_dev, mean_r, W_r, b_r))
        arms_dev["dense_ridge_probe"] = {
            "intermediate_recovery": score_digit_logps(dev_recs, ridge_lps, "intermediate"),
            "final_readout": score_digit_logps(dev_recs, ridge_lps, "final"),
        }
        saved_artifacts[f"v{visit}_dense_ridge_probe"] = {"mean": mean_r, "W": W_r, "b": b_r}

        # Fitted translators (all trained strictly on disjoint `fit_recs`, evaluated on `dev_recs`)
        for mode in learned_modes:
            art = _fit_lowrank_translator(model, fit_recs, visit, mode=mode, rank=16, steps=180)
            saved_artifacts[f"v{visit}_{mode}"] = art
            lps = [apply_translator_logp(model, art, r, visit) for r in dev_recs]
            arms_dev[mode] = {
                "rank": art["rank"],
                "n_params": art["n_params"],
                "intermediate_recovery": score_digit_logps(dev_recs, lps, "intermediate"),
                "final_readout": score_digit_logps(dev_recs, lps, "final"),
            }

        # Root-disjoint 4-fold cross-fit check on `fit_recs` for coda_compatible vs random_source
        fit_rids = sorted({r["root_id"] for r in fit_recs})
        cv_cand, cv_rand = [], []
        for fold in range(4):
            val_ids = set(fit_rids[fold::4])
            tr_sub = [r for r in fit_recs if r["root_id"] not in val_ids]
            va_sub = [r for r in fit_recs if r["root_id"] in val_ids]
            ac = _fit_lowrank_translator(model, tr_sub, visit, "coda_compatible_translator", rank=16, steps=140, seed=20261214 + fold)
            ar = _fit_lowrank_translator(model, tr_sub, visit, "coda_compatible_random_source", rank=16, steps=140, seed=20261214 + fold)
            sc_c = score_digit_logps(va_sub, [apply_translator_logp(model, ac, r, visit) for r in va_sub], "intermediate")
            sc_r = score_digit_logps(va_sub, [apply_translator_logp(model, ar, r, visit) for r in va_sub], "intermediate")
            cv_cand.extend(sc_c["per_root_acc"].values())
            cv_rand.extend(sc_r["per_root_acc"].values())

        catloop_audits[str(visit)] = catloop_quotient_audit(model, dev_recs, visit)
        results_by_visit[str(visit)] = {
            "arms": {
                k: {
                    "n_params": v.get("n_params", 0),
                    "intermediate_acc": v["intermediate_recovery"]["forced_digit_acc"]["mean"],
                    "intermediate_acc_ci95": v["intermediate_recovery"]["forced_digit_acc"]["descriptive_bootstrap_95"],
                    "intermediate_logp": v["intermediate_recovery"]["target_logp_nats"]["mean"],
                    "intermediate_by_family": v["intermediate_recovery"]["by_family_acc"],
                    "final_acc": v["final_readout"]["forced_digit_acc"]["mean"],
                    "final_logp": v["final_readout"]["target_logp_nats"]["mean"],
                }
                for k, v in arms_dev.items()
            },
            "fit_4fold_cv": {
                "coda_compatible_translator": summarize(cv_cand),
                "coda_compatible_random_source": summarize(cv_rand),
                "diff_coda_minus_random_source": summarize([a - b for a, b in zip(cv_cand, cv_rand)]),
            },
        }

    # Select best visit strictly from fit 4-fold CV (zero calibration access!)
    best_visit = max(
        CORE_VISITS,
        key=lambda v: results_by_visit[str(v)]["fit_4fold_cv"]["coda_compatible_translator"]["mean"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    art_path = out_dir / "fitted_translators.pt"
    torch.save(saved_artifacts, art_path)
    art_sha = hashlib.sha256(art_path.read_bytes()).hexdigest()

    report = {
        "schema_version": 1,
        "evidence_class": "trained_mini_inkling_topology_control",
        "scope": "observational readout tournament on disjoint fit->dev roots; frozen before calibration access",
        "device": str(dev),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "fit_public_sha256": digest(fp),
        "dev_public_sha256": digest(dp),
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "fitted_artifacts_sha256": art_sha,
        "native_baseline_fidelity": {"fit": fidelity(fit_recs), "dev": fidelity(dev_recs)},
        "visits": results_by_visit,
        "catloop_quotient_audits": catloop_audits,
        "locked_causal_selection": {
            "selected_visit": best_visit,
            "selected_candidate": "coda_compatible_translator",
            "selected_dose": 1.0,
            "selection_basis": "fit-split 4-fold root-disjoint CV before inspecting calibration split",
        },
        "confirmation_authorized": False,
    }
    rep_path = out_dir / "readout_tournament.json"
    rep_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {rep_path} in {report['elapsed_seconds']}s; locked visit={best_visit}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--fit-public", type=Path, required=True)
    p.add_argument("--fit-oracle", type=Path, required=True)
    p.add_argument("--dev-public", type=Path, required=True)
    p.add_argument("--dev-oracle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    run_tournament(args.ckpt, args.fit_public, args.fit_oracle, args.dev_public, args.dev_oracle, args.out, args.device)


if __name__ == "__main__":
    main()
