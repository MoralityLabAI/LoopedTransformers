"""Phase E & F Mechanistic Utility Prediction Tournament + EvalMath Power Preflight.

Evaluates all 8 feature families (and Phase F spectral/Transcendgram incremental value-of-information
ablations) under strict root-grouped K-fold CV AND leave-one-family-out (LOFO) generalization.

Predicts separately:
  p_+(Z) = Pr(u = +1 | Z)
  p_-(Z) = Pr(u = -1 | Z)
with signed expected utility s(Z) = p_+(Z) - p_-(Z), full calibration (Brier, ECE),
repair/regression/churn-sign AUROCs, coverage, oracle-headroom recovery, realized
regression rates, full observation-cost accounting, compute-adjusted net utility V_lambda,
and live EvalMath preflight.py + FSI-01 development diagnostics.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


EVALMATH_PREFLIGHT = Path(
    r"C:\Users\patri\.gemini\antigravity\brain\fe27686e-7d38-4c50-860d-7286bc946c06\scratch\EvalMath\skills\evalmath-mechinterp-power\scripts\preflight.py"
)
EVALMATH_SRC = Path(
    r"C:\Users\patri\.gemini\antigravity\brain\fe27686e-7d38-4c50-860d-7286bc946c06\scratch\EvalMath\src"
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def fit_predict_oof_probs(
    X: np.ndarray,
    y_pos: np.ndarray,
    y_neg: np.ndarray,
    groups: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    C: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit separate L2-regularized models for p_+(Z) and p_-(Z) strictly inside each fold."""
    n = len(y_pos)
    p_pos = np.zeros(n, dtype=np.float64)
    p_neg = np.zeros(n, dtype=np.float64)

    for tr, te in splits:
        scaler = StandardScaler()
        X_tr = np.nan_to_num(scaler.fit_transform(X[tr]), nan=0.0, posinf=0.0, neginf=0.0)
        X_te = np.nan_to_num(scaler.transform(X[te]), nan=0.0, posinf=0.0, neginf=0.0)

        for y_arr, out_arr in ((y_pos, p_pos), (y_neg, p_neg)):
            yt = y_arr[tr]
            if len(np.unique(yt)) < 2:
                out_arr[te] = float(np.mean(yt))
            else:
                clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
                clf.fit(X_tr, yt)
                out_arr[te] = clf.predict_proba(X_te)[:, 1]
    return p_pos, p_neg


def build_feature_matrices(rows: list[dict[str, Any]], arm_key: str, n_layers: int) -> tuple[dict[str, dict[str, Any]], np.ndarray]:
    """Assemble all feature families with explicit availability cut and per-example extra layer cost."""
    # Determine exact window & coda costs from first row
    w0, w1 = rows[0]["window"]
    m_win = w1 - w0 + 1
    n_coda = n_layers - 1 - w1
    arm0 = rows[0]["arms"][arm_key]
    arm_extra_layers = int(arm0["total_layer_visits"]) - int(rows[0]["base_layer_visits"])
    # For euler_win_k3 with intermediate_coda=True during capture, separate the pure loop cost from intermediate coda cost
    pure_loop_extra_layers = int(arm0["window_layers"]) - m_win
    mid_coda_extra_layers = int(arm0["coda_layers"]) - n_coda

    def _extract_dict_mat(extractor) -> tuple[np.ndarray, list[str]]:
        dicts = [extractor(r) for r in rows]
        keys = sorted(dicts[0].keys())
        mat = np.array([[float(d.get(k, 0.0)) for k in keys] for d in dicts], dtype=np.float64)
        return mat, keys

    X_conf, k_conf = _extract_dict_mat(lambda r: r["features"]["confidence"])
    X_res, k_res = _extract_dict_mat(lambda r: r["features"]["residual_geometry"])
    X_w, k_w = _extract_dict_mat(lambda r: r["features"]["weight_geometry"])
    X_dyn, k_dyn = _extract_dict_mat(lambda r: r["features"]["local_dynamics"])
    X_obs, k_obs = _extract_dict_mat(lambda r: r["features"]["observability"])

    has_traj = arm_key in rows[0]["features"]["trajectory_by_arm"]
    if has_traj:
        X_traj, k_traj = _extract_dict_mat(lambda r: r["features"]["trajectory_by_arm"][arm_key])
        X_spec, k_spec = _extract_dict_mat(lambda r: r["features"]["spectral_by_arm"][arm_key])
    else:
        # Fallback to euler_win_k2 trajectory if arm wasn't in trajectory_by_arm
        fb = next(iter(rows[0]["features"]["trajectory_by_arm"].keys()))
        X_traj, k_traj = _extract_dict_mat(lambda r: r["features"]["trajectory_by_arm"][fb])
        X_spec, k_spec = _extract_dict_mat(lambda r: r["features"]["spectral_by_arm"][fb])

    # Split spectral into sub-instruments for Phase F incremental VoI ablation
    fourier_idx = [i for i, k in enumerate(k_spec) if k.startswith("fourier_")]
    transcend_idx = [i for i, k in enumerate(k_spec) if k.startswith("transcend_")]
    dmd_nonnormal_idx = [i for i, k in enumerate(k_spec) if k.startswith("dmd_") or "nonnormal" in k or "transient" in k]
    cert_idx = [i for i, k in enumerate(k_traj) if "u1_" in k or "margin_cert" in k or "disp" in k]

    # Exact observation cost in extra transformer layers ABOVE baseline pass (L layers):
    # Note: baseline confidence is already produced when computing baseline answer B,
    # while deciding BEFORE baseline coda would save n_coda layers when looping without baseline.
    # Here we report extra layers above baseline (so baseline pass = L layers is the reference).
    families: dict[str, dict[str, Any]] = {
        "residual_geometry": {
            "X": X_res,
            "names": k_res,
            "cut": "Z_pre_no_coda",
            "obs_extra_layers": 0,
            "always_pays_loop": False,
        },
        "weight_geometry": {
            "X": X_w,
            "names": k_w,
            "cut": "Z_pre_no_coda",
            "obs_extra_layers": 0,
            "always_pays_loop": False,
        },
        "confidence": {
            "X": X_conf,
            "names": k_conf,
            "cut": "Z_pre_with_base_coda",
            "obs_extra_layers": 0,  # baseline coda already computed for baseline answer; noted explicitly
            "requires_base_coda": True,
            "always_pays_loop": False,
        },
        "pre_conf_res_weight": {
            "X": np.hstack([X_conf, X_res, X_w]),
            "names": k_conf + k_res + k_w,
            "cut": "Z_pre_with_base_coda",
            "obs_extra_layers": 0,
            "requires_base_coda": True,
            "always_pays_loop": False,
        },
        "local_dynamics": {
            "X": X_dyn,
            "names": k_dyn,
            "cut": "Z_pre_probe",
            "obs_extra_layers": 2 * m_win,  # 2 directional window probes
            "always_pays_loop": False,
        },
        "observability": {
            "X": X_obs,
            "names": k_obs,
            "cut": "Z_pre_coda_probe",
            "obs_extra_layers": n_coda,  # 1 perturbed coda evaluation
            "always_pays_loop": False,
        },
        "pre_all_combined": {
            "X": np.hstack([X_conf, X_res, X_w, X_dyn, X_obs]),
            "names": k_conf + k_res + k_w + k_dyn + k_obs,
            "cut": "Z_pre_probe_all",
            "obs_extra_layers": 2 * m_win + n_coda,
            "requires_base_coda": True,
            "always_pays_loop": False,
        },
        "trajectory_history": {
            "X": X_traj,
            "names": k_traj,
            "cut": "Z_post_rollout",
            "obs_extra_layers": pure_loop_extra_layers + max(0, mid_coda_extra_layers),
            "always_pays_loop": True,
        },
        "spectral_dynamics": {
            "X": X_spec,
            "names": k_spec,
            "cut": "Z_post_spectral",
            "obs_extra_layers": pure_loop_extra_layers,
            "always_pays_loop": True,
        },
        "post_all_combined": {
            "X": np.hstack([X_conf, X_res, X_w, X_dyn, X_obs, X_traj, X_spec]),
            "names": k_conf + k_res + k_w + k_dyn + k_obs + k_traj + k_spec,
            "cut": "Z_post_all",
            "obs_extra_layers": 2 * m_win + n_coda + pure_loop_extra_layers + max(0, mid_coda_extra_layers),
            "always_pays_loop": True,
        },
        # Phase F incremental ablations: Base(conf+res) + each spectral / Transcendgram instrument!
        "phaseF_base_conf_res": {
            "X": np.hstack([X_conf, X_res]),
            "names": k_conf + k_res,
            "cut": "Z_pre_with_base_coda",
            "obs_extra_layers": 0,
            "always_pays_loop": False,
        },
        "phaseF_plus_fourier": {
            "X": np.hstack([X_conf, X_res, X_spec[:, fourier_idx]]),
            "names": k_conf + k_res + [k_spec[i] for i in fourier_idx],
            "cut": "Z_post_spectral",
            "obs_extra_layers": pure_loop_extra_layers,
            "always_pays_loop": True,
        },
        "phaseF_plus_transcendgram_width": {
            "X": np.hstack([X_conf, X_res, X_spec[:, transcend_idx]]),
            "names": k_conf + k_res + [k_spec[i] for i in transcend_idx],
            "cut": "Z_post_spectral",
            "obs_extra_layers": pure_loop_extra_layers,
            "always_pays_loop": True,
        },
        "phaseF_plus_dmd_nonnormal": {
            "X": np.hstack([X_conf, X_res, X_spec[:, dmd_nonnormal_idx]]),
            "names": k_conf + k_res + [k_spec[i] for i in dmd_nonnormal_idx],
            "cut": "Z_post_spectral",
            "obs_extra_layers": pure_loop_extra_layers,
            "always_pays_loop": True,
        },
        "phaseF_plus_certified_bounds": {
            "X": np.hstack([X_conf, X_res, X_traj[:, cert_idx]]),
            "names": k_conf + k_res + [k_traj[i] for i in cert_idx],
            "cut": "Z_post_rollout",
            "obs_extra_layers": pure_loop_extra_layers,
            "always_pays_loop": True,
        },
        "phaseF_plus_observability": {
            "X": np.hstack([X_conf, X_res, X_obs]),
            "names": k_conf + k_res + k_obs,
            "cut": "Z_pre_coda_probe",
            "obs_extra_layers": n_coda,
            "always_pays_loop": False,
        },
    }
    u_signed = np.array([int(r["arms"][arm_key]["signed_u"]) for r in rows], dtype=np.int64)
    return families, u_signed


def evaluate_selector(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    u_signed: np.ndarray,
    base_correct: np.ndarray,
    base_layers: int,
    loop_extra_layers: int,
    obs_extra_layers: int,
    always_pays_loop: bool,
    coda_extra_if_loop: int,
    lambdas: tuple[float, ...] = (0.0, 0.001, 0.002, 0.005, 0.01),
) -> dict[str, Any]:
    """Compute complete calibration, AUROC, coverage, oracle recovery, and compute-adjusted utility."""
    y_pos = (u_signed == 1).astype(np.int64)
    y_neg = (u_signed == -1).astype(np.int64)
    s = p_pos - p_neg
    n = len(u_signed)

    # Churn-only mask (does s(Z) distinguish repairs from regressions among flipped cases?)
    churn_mask = u_signed != 0
    churn_y = (u_signed[churn_mask] == 1).astype(np.int64)
    churn_s = s[churn_mask]

    # Empirical TV distance between score quartiles of repairs vs regressions (connects to Theorem 3.4!)
    emp_tv_s = None
    if np.sum(y_pos) >= 2 and np.sum(y_neg) >= 2:
        qs = np.quantile(s, [0.0, 0.25, 0.5, 0.75, 1.0])
        qs[0] -= 1e-9
        qs[-1] += 1e-9
        h_pos, _ = np.histogram(s[y_pos == 1], bins=qs)
        h_neg, _ = np.histogram(s[y_neg == 1], bins=qs)
        p_h = h_pos / max(int(np.sum(h_pos)), 1)
        q_h = h_neg / max(int(np.sum(h_neg)), 1)
        emp_tv_s = float(0.5 * np.sum(np.abs(p_h - q_h)))

    # Policy at lambda=0: select loop when s(Z) > 0
    sel0 = (s > 0.0).astype(np.int64)
    realized_u0 = sel0 * u_signed
    realized_acc0 = float(np.mean(base_correct + realized_u0))
    base_acc = float(np.mean(base_correct))
    cand_acc = float(np.mean(base_correct + u_signed))
    best_static_acc = max(base_acc, cand_acc)
    oracle_headroom = float(np.mean(y_pos))
    net_over_base = float(np.mean(realized_u0))
    net_over_static = realized_acc0 - best_static_acc
    sel_repairs = int(np.sum((sel0 == 1) & (u_signed == 1)))
    sel_regressions = int(np.sum((sel0 == 1) & (u_signed == -1)))
    coverage = float(np.mean(sel0))

    # Matched-coverage random baseline (expected gain = coverage * E[u_signed])
    rand_matched_net = coverage * float(np.mean(u_signed))

    # Total realized extra layers per example ABOVE baseline:
    # - Always pay obs_extra_layers (probe / rollout cost)
    # - If not already paying loop in obs, pay (loop_extra_layers + coda_extra_if_loop) when sel == 1
    # - If always_pays_loop (Z_post), loop was already executed; still pay candidate coda on all examples
    if always_pays_loop:
        mean_extra_layers_0 = float(obs_extra_layers + coda_extra_if_loop)
    else:
        mean_extra_layers_0 = float(obs_extra_layers + coverage * (loop_extra_layers + coda_extra_if_loop))

    # Compute-adjusted utility across lambda (per extra layer normalized by base_layers, i.e., fractional passes!)
    by_lambda: dict[str, dict[str, float]] = {}
    for lam in lambdas:
        if always_pays_loop:
            # Already paid loop+obs; marginal cost of selecting loop answer is 0
            sel_l = (s > 0.0).astype(np.int64)
            cov_l = float(np.mean(sel_l))
            extra_frac = (obs_extra_layers + coda_extra_if_loop) / float(base_layers)
        else:
            marg_frac = (loop_extra_layers + coda_extra_if_loop) / float(base_layers)
            sel_l = (s > lam * marg_frac).astype(np.int64)
            cov_l = float(np.mean(sel_l))
            extra_frac = (obs_extra_layers + cov_l * (loop_extra_layers + coda_extra_if_loop)) / float(base_layers)
        u_l = float(np.mean(sel_l * u_signed))
        net_v = u_l - lam * extra_frac
        by_lambda[str(lam)] = {
            "coverage": round(cov_l, 4),
            "acc_gain_over_base": round(u_l, 5),
            "extra_pass_equiv": round(extra_frac, 4),
            "compute_adjusted_V": round(net_v, 5),
        }

    return {
        "n": n,
        "auroc_repair": safe_auroc(y_pos, p_pos),
        "auroc_regression": safe_auroc(y_neg, p_neg),
        "auroc_churn_sign": safe_auroc(churn_y, churn_s) if len(churn_y) >= 4 else None,
        "emp_tv_quartile_s": emp_tv_s,
        "brier_pos": float(brier_score_loss(y_pos, p_pos)),
        "brier_neg": float(brier_score_loss(y_neg, p_neg)),
        "ece_pos": expected_calibration_error(y_pos, p_pos),
        "ece_neg": expected_calibration_error(y_neg, p_neg),
        "coverage_lam0": round(coverage, 4),
        "selected_repairs": sel_repairs,
        "selected_regressions": sel_regressions,
        "base_acc": round(base_acc, 5),
        "always_loop_acc": round(cand_acc, 5),
        "selector_acc_lam0": round(realized_acc0, 5),
        "net_over_base_lam0": round(net_over_base, 5),
        "net_over_best_static_lam0": round(net_over_static, 5),
        "random_matched_net_over_base": round(rand_matched_net, 5),
        "oracle_headroom_over_base": round(oracle_headroom, 5),
        "oracle_recovery_frac": round(net_over_base / oracle_headroom, 4) if oracle_headroom > 0 else None,
        "mean_extra_layers_lam0": round(mean_extra_layers_0, 2),
        "mean_total_layers_lam0": round(base_layers + mean_extra_layers_0, 2),
        "by_lambda": by_lambda,
        "sel0_mask": sel0.tolist(),
    }


def evaluate_lazy_two_stage_spectral(
    rows: list[dict[str, Any]],
    p_pos_cheap: np.ndarray,
    p_neg_cheap: np.ndarray,
    p_pos_spec: np.ndarray,
    p_neg_spec: np.ndarray,
    u_signed: np.ndarray,
    base_correct: np.ndarray,
    base_layers: int,
    loop_extra_layers: int,
    coda_layers: int,
) -> dict[str, Any]:
    """Phase F: Lazy evaluation of spectral features ONLY on uncertain baseline-margin inputs."""
    margins = np.array([float(r["base_margin"]) for r in rows], dtype=np.float64)
    results = {}
    for q_frac in (0.15, 0.25, 0.40, 0.60):
        thr = float(np.quantile(margins, q_frac))
        uncertain = margins <= thr
        # On certain inputs: commit baseline (cost 0); on uncertain inputs: run loop + spectral check, keep loop iff s_spec > 0
        s_spec = p_pos_spec - p_neg_spec
        sel = np.where(uncertain & (s_spec > 0.0), 1, 0)
        net_u = float(np.mean(sel * u_signed))
        # Extra layers: only uncertain fraction runs the loop + candidate coda!
        extra_layers = float(np.mean(uncertain) * (loop_extra_layers + coda_layers))
        results[f"lazy_q{int(q_frac*100)}"] = {
            "margin_threshold": round(thr, 4),
            "probe_fraction": round(float(np.mean(uncertain)), 4),
            "commit_loop_fraction": round(float(np.mean(sel)), 4),
            "net_over_base": round(net_u, 5),
            "mean_extra_layers": round(extra_layers, 2),
            "net_v_lam001": round(net_u - 0.01 * (extra_layers / base_layers), 5),
        }
    return results


def run_evalmath_preflight_and_fsi(
    rows: list[dict[str, Any]],
    cand_correct_vec: list[int],
    ctrl_correct_vec: list[int],
    sham_correct_vec: list[int],
    experiment_id: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Run actual EvalMath preflight.py (--report --strict) and FSI-01 gate on dev pilot data."""
    n = len(rows)
    pilot_rows = []
    for r, cc, bc, sc in zip(rows, cand_correct_vec, ctrl_correct_vec, sham_correct_vec):
        pilot_rows.append({
            "unit_id": r["root_id"],
            "paired_effect": str(int(cc) - int(bc)),
            "sham_effects": [str(int(sc) - int(bc))],
        })

    pilot_payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "original_question_root",
        "alpha": "0.05",
        "scientific_min_effect": "0.02",
        "target_effect": "0.05",
        "measurement_resolution": f"1/{max(n, 1)}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 2,
        "confirm_units_planned": 512,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    pilot_path = out_dir / f"pilot_{experiment_id}.json"
    pilot_path.write_text(json.dumps(pilot_payload, indent=2) + "\n", encoding="utf-8")

    preflight_out: dict[str, Any] = {"available": EVALMATH_PREFLIGHT.exists()}
    if EVALMATH_PREFLIGHT.exists():
        proc = subprocess.run(
            [sys.executable, str(EVALMATH_PREFLIGHT), "--pilot", str(pilot_path), "--report", "--strict"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        preflight_out["exit_code"] = proc.returncode
        preflight_out["stderr"] = proc.stderr.strip()
        try:
            preflight_out["parsed"] = json.loads(proc.stdout)
        except Exception:
            preflight_out["stdout"] = proc.stdout.strip()

    # Also run repo's evalmath_fsi_gate.py in honest development-only mode (sealed_readout=False!)
    cases_path = out_dir / f"dev_fsi_cases_{experiment_id}.jsonl"
    with cases_path.open("w", encoding="utf-8") as f:
        for r, cc, bc in zip(rows, cand_correct_vec, ctrl_correct_vec):
            f.write(json.dumps({
                "case_id": r["case_id"],
                "root_id": r["root_id"],
                "candidate_correct": int(cc),
                "control_correct": int(bc),
            }) + "\n")

    reg_payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "target_population": "development_only_benign_3family_roots",
        "evaluation_mode": "sampled",
        "alpha": "0.05",
        "minimum_effect": "0.02",
        "planned_comparisons": 2,
        "hypothesis_preregistered": False,
        "sealed_readout": False,
        "clusters_independent": True,
        "exchangeable_pair_labels": True,
        "min_independent_clusters": 64,
        "bootstrap_resamples": 1024,
        "resample_seed": 20261215,
    }
    reg_path = out_dir / f"dev_fsi_reg_{experiment_id}.json"
    reg_path.write_text(json.dumps(reg_payload, indent=2) + "\n", encoding="utf-8")
    fsi_report_path = out_dir / f"dev_fsi_report_{experiment_id}.json"

    fsi_out: dict[str, Any] = {"available": EVALMATH_SRC.exists()}
    if EVALMATH_SRC.exists():
        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = f"{EVALMATH_SRC};{Path(__file__).resolve().parents[2]}"
        proc2 = subprocess.run(
            [
                sys.executable,
                "-m",
                "research_gym.scripts.evalmath_fsi_gate",
                "--cases",
                str(cases_path),
                "--registration",
                str(reg_path),
                "--report",
                str(fsi_report_path),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        fsi_out["exit_code"] = proc2.returncode
        fsi_out["stdout"] = proc2.stdout.strip()
        fsi_out["stderr"] = proc2.stderr.strip()
        if fsi_report_path.exists():
            fsi_out["report"] = json.loads(fsi_report_path.read_text(encoding="utf-8"))

    return {"preflight": preflight_out, "fsi_dev_gate": fsi_out}


def run_tournament_for_file(jsonl_path: Path, arm_key: str, n_layers: int, out_dir: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    families, u_signed = build_feature_matrices(rows, arm_key, n_layers)
    base_correct = np.array([int(r["base_correct"]) for r in rows], dtype=np.int64)
    y_pos = (u_signed == 1).astype(np.int64)
    y_neg = (u_signed == -1).astype(np.int64)
    groups = np.array([r["root_id"] for r in rows])
    fams = np.array([r["family"] for r in rows])

    w0, w1 = rows[0]["window"]
    m_win = w1 - w0 + 1
    n_coda = n_layers - 1 - w1
    base_layers = int(rows[0]["base_layer_visits"])
    loop_extra_layers = int(rows[0]["arms"][arm_key]["window_layers"]) - m_win

    # 1. Root-grouped 8-fold CV splits
    gkf = GroupKFold(n_splits=min(8, len(np.unique(groups))))
    cv_splits = list(gkf.split(np.zeros(len(rows)), y_pos, groups))

    # 2. Strict Leave-One-Family-Out (LOFO) splits
    uniq_fams = sorted(set(fams.tolist()))
    lofo_splits = [
        (np.where(fams != f)[0], np.where(fams == f)[0])
        for f in uniq_fams
    ]

    cv_results: dict[str, Any] = {}
    lofo_results: dict[str, Any] = {}
    oof_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for fname, spec in families.items():
        X = spec["X"]
        p_pos_cv, p_neg_cv = fit_predict_oof_probs(X, y_pos, y_neg, groups, cv_splits)
        oof_store[fname] = (p_pos_cv, p_neg_cv)
        cv_results[fname] = {
            "cut": spec["cut"],
            "n_features": int(X.shape[1]),
            "obs_extra_layers": int(spec["obs_extra_layers"]),
            **evaluate_selector(
                p_pos_cv, p_neg_cv, u_signed, base_correct,
                base_layers=base_layers,
                loop_extra_layers=loop_extra_layers,
                obs_extra_layers=int(spec["obs_extra_layers"]),
                always_pays_loop=bool(spec["always_pays_loop"]),
                coda_extra_if_loop=n_coda,
            ),
        }
        p_pos_lo, p_neg_lo = fit_predict_oof_probs(X, y_pos, y_neg, groups, lofo_splits)
        lofo_results[fname] = {
            "cut": spec["cut"],
            "n_features": int(X.shape[1]),
            "obs_extra_layers": int(spec["obs_extra_layers"]),
            **evaluate_selector(
                p_pos_lo, p_neg_lo, u_signed, base_correct,
                base_layers=base_layers,
                loop_extra_layers=loop_extra_layers,
                obs_extra_layers=int(spec["obs_extra_layers"]),
                always_pays_loop=bool(spec["always_pays_loop"]),
                coda_extra_if_loop=n_coda,
            ),
        }

    # Phase F lazy two-stage spectral evaluation
    lazy_spectral = evaluate_lazy_two_stage_spectral(
        rows,
        oof_store["phaseF_base_conf_res"][0],
        oof_store["phaseF_base_conf_res"][1],
        oof_store["phaseF_plus_transcendgram_width"][0],
        oof_store["phaseF_plus_transcendgram_width"][1],
        u_signed,
        base_correct,
        base_layers=base_layers,
        loop_extra_layers=loop_extra_layers,
        coda_layers=n_coda,
    )

    # Phase F incremental VoI table (delta vs base conf+res)
    base_f = cv_results["phaseF_base_conf_res"]
    phase_f_voi = {}
    for k in (
        "phaseF_plus_fourier",
        "phaseF_plus_transcendgram_width",
        "phaseF_plus_dmd_nonnormal",
        "phaseF_plus_certified_bounds",
        "phaseF_plus_observability",
    ):
        cur = cv_results[k]
        delta_net = cur["net_over_base_lam0"] - base_f["net_over_base_lam0"]
        delta_layers = cur["mean_extra_layers_lam0"] - base_f["mean_extra_layers_lam0"]
        delta_v005 = cur["by_lambda"]["0.005"]["compute_adjusted_V"] - base_f["by_lambda"]["0.005"]["compute_adjusted_V"]
        phase_f_voi[k] = {
            "delta_net_acc_lam0": round(delta_net, 5),
            "delta_auroc_churn_sign": None if (cur["auroc_churn_sign"] is None or base_f["auroc_churn_sign"] is None)
            else round(cur["auroc_churn_sign"] - base_f["auroc_churn_sign"], 4),
            "delta_mean_extra_layers": round(delta_layers, 2),
            "delta_compute_adj_V_lam005": round(delta_v005, 5),
            "cost_justified_at_lam005": bool(delta_v005 > 0.0),
        }

    # Run EvalMath preflight + FSI-01 on primary pre-incremental selector (`pre_conf_res_weight`) vs baseline AND vs always_loop
    sel_mask = np.array(cv_results["pre_conf_res_weight"]["sel0_mask"], dtype=np.int64)
    rng_sham = np.random.default_rng(20261215)
    sham_mask = rng_sham.permutation(sel_mask)  # exact matched-coverage label-blind random permutation sham!
    sel_correct = (base_correct + sel_mask * u_signed).tolist()
    sham_correct = (base_correct + sham_mask * u_signed).tolist()
    loop_correct = (base_correct + u_signed).tolist()
    base_list = base_correct.tolist()
    tag = f"{jsonl_path.stem}_{arm_key}"
    evalmath_vs_base = run_evalmath_preflight_and_fsi(rows, sel_correct, base_list, sham_correct, f"{tag}_sel_vs_base", out_dir)
    evalmath_vs_loop = run_evalmath_preflight_and_fsi(rows, sel_correct, loop_correct, sham_correct, f"{tag}_sel_vs_loop", out_dir)

    # Strip verbose masks before saving main JSON
    for d in (cv_results, lofo_results):
        for v in d.values():
            v.pop("sel0_mask", None)

    report = {
        "evidence_class": "development_only_observational_cv; confirmation_unopened",
        "source_jsonl": jsonl_path.name,
        "arm_key": arm_key,
        "n_cases": len(rows),
        "n_unique_roots": len(set(groups.tolist())),
        "arm_summary": {
            "base_acc": float(np.mean(base_correct)),
            "always_loop_acc": float(np.mean(base_correct + u_signed)),
            "n01_repairs": int(np.sum(u_signed == 1)),
            "n10_regressions": int(np.sum(u_signed == -1)),
            "churn_mass": float(np.mean(u_signed != 0)),
            "oracle_headroom": float(np.mean(u_signed == 1)),
        },
        "root_grouped_cv8": cv_results,
        "leave_one_family_out": lofo_results,
        "phase_f_incremental_voi": phase_f_voi,
        "phase_f_lazy_two_stage_spectral": lazy_spectral,
        "evalmath_sel_vs_base": evalmath_vs_base,
        "evalmath_sel_vs_loop": evalmath_vs_loop,
    }
    out_path = out_dir / f"tournament_{jsonl_path.stem}_{arm_key}.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-jsonl", type=Path, required=True)
    parser.add_argument("--arm", type=str, default="euler_win_k3")
    parser.add_argument("--n-layers", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "receipts")
    args = parser.parse_args()

    rep = run_tournament_for_file(args.cases_jsonl, args.arm, args.n_layers, args.out_dir)
    print(f"\n=== TOURNAMENT: {args.cases_jsonl.name} | arm={args.arm} (n={rep['n_cases']}) ===")
    s = rep["arm_summary"]
    print(f"Base={s['base_acc']*100:.2f}% | AlwaysLoop={s['always_loop_acc']*100:.2f}% | n01={s['n01_repairs']} n10={s['n10_regressions']} | Churn={s['churn_mass']*100:.1f}%")
    print(f"{'Family':<32} {'Cut':<20} {'AUC+':>6} {'AUC-':>6} {'Sign':>6} {'Cov':>6} {'NetB':>7} {'NetS':>7} {'+Lay':>6} {'V(.005)':>8}")
    for fname, m in rep["root_grouped_cv8"].items():
        a_p = f"{m['auroc_repair']:.3f}" if m["auroc_repair"] is not None else "  n/a"
        a_n = f"{m['auroc_regression']:.3f}" if m["auroc_regression"] is not None else "  n/a"
        a_s = f"{m['auroc_churn_sign']:.3f}" if m["auroc_churn_sign"] is not None else "  n/a"
        v5 = m["by_lambda"]["0.005"]["compute_adjusted_V"]
        print(
            f"{fname:<32} {m['cut']:<20} {a_p:>6} {a_n:>6} {a_s:>6} "
            f"{m['coverage_lam0']*100:5.1f}% {m['net_over_base_lam0']*100:+6.2f}% "
            f"{m['net_over_best_static_lam0']*100:+6.2f}% {m['mean_extra_layers_lam0']:6.1f} {v5*100:+7.2f}%"
        )


if __name__ == "__main__":
    main()
