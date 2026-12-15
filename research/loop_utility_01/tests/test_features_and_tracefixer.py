"""Unit tests for Phase E/F mechanistic & spectral/Transcendgram features and Phase H TraceFixer."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from research.loop_utility_01.benchmarks import build_dev_suite
from research.loop_utility_01.features import (
    extract_confidence_features,
    extract_trajectory_and_spectral_features,
)
from research.loop_utility_01.run_prediction_tournament import evaluate_selector
from research.loop_utility_01.tracefixer_demo import run_tracefixer_demo


def test_spectral_features_detect_oscillation_and_nonnormal_transient_growth():
    # 1. Purely alternating oscillatory trajectory -> high Fourier oscillatory fraction
    d = 16
    v = torch.zeros(d)
    v[0] = 1.0
    osc_states = [((-1.0) ** k) * v for k in range(5)]
    _, spec_osc = extract_trajectory_and_spectral_features(
        osc_states, base_endpoint=osc_states[1], final_endpoint=osc_states[-1],
        base_margin=2.0, coda_sens_inf=0.1, local_L_hat=0.5, K=4,
    )
    assert spec_osc["fourier_high_osc_frac"] > 0.5
    assert spec_osc["transcend_traj_width"] > 0.0

    # 2. Non-normal Jordan-block dynamics A = [[0.8, 4.0], [0, 0.8]] -> transient growth > 1 & Henrici > 0
    A = np.array([[0.8, 4.0], [0.0, 0.8]], dtype=np.float64)
    z = np.array([0.0, 1.0], dtype=np.float64)
    nn_states = []
    for _ in range(5):
        vec = np.zeros(d, dtype=np.float64)
        vec[:2] = z
        nn_states.append(torch.from_numpy(vec).float())
        z = A @ z
    traj_nn, spec_nn = extract_trajectory_and_spectral_features(
        nn_states, base_endpoint=nn_states[1], final_endpoint=nn_states[-1],
        base_margin=10.0, coda_sens_inf=0.1, local_L_hat=1.0, K=4,
    )
    assert spec_nn["nonnormal_henrici"] > 1.0
    assert spec_nn["transient_growth_p4"] > 1.5
    assert traj_nn["emp_disp_norm"] > 0.0


def test_margin_preservation_certificate_indicator():
    d = 8
    z0 = torch.zeros(d)
    u = torch.ones(d)
    r = u + 0.01 * torch.ones(d)
    traj_safe, _ = extract_trajectory_and_spectral_features(
        [z0, r], base_endpoint=u, final_endpoint=r,
        base_margin=5.0, coda_sens_inf=0.5, local_L_hat=0.5, K=2,
    )
    assert traj_safe["margin_cert_safe"] == 1.0
    assert traj_safe["margin_cert_ratio"] < 1.0

    traj_unsafe, _ = extract_trajectory_and_spectral_features(
        [z0, r], base_endpoint=u, final_endpoint=r,
        base_margin=0.01, coda_sens_inf=5.0, local_L_hat=0.5, K=2,
    )
    assert traj_unsafe["margin_cert_safe"] == 0.0
    assert traj_unsafe["margin_cert_ratio"] > 1.0


def test_evaluate_selector_perfect_vs_anti_predictive():
    u = np.array([1, 1, -1, -1, 0, 0, 0, 0], dtype=np.int64)
    base_c = np.array([0, 0, 1, 1, 1, 1, 0, 0], dtype=np.int64)
    p_pos = np.array([0.9, 0.8, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2])
    p_neg = np.array([0.1, 0.1, 0.9, 0.8, 0.2, 0.2, 0.2, 0.2])
    res = evaluate_selector(
        p_pos, p_neg, u, base_c,
        base_layers=28, loop_extra_layers=4, obs_extra_layers=0,
        always_pays_loop=False, coda_extra_if_loop=12,
    )
    assert res["auroc_churn_sign"] == 1.0
    assert res["selected_repairs"] == 2
    assert res["selected_regressions"] == 0
    assert res["oracle_recovery_frac"] == 1.0
    assert res["net_over_base_lam0"] == 0.25


def test_tracefixer_demo_guarantees_zero_verified_regressions(tmp_path: Path):
    items = build_dev_suite(n_per_family=4)
    jsonl = tmp_path / "synthetic_cases.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for idx, it in enumerate(items):
            # Half baseline right (loop regresses them!), half baseline wrong (loop repairs half of them!)
            if idx % 2 == 0:
                b_pred = it.answer_idx
                l_pred = (it.answer_idx + 1) % 4  # regression!
            else:
                b_pred = (it.answer_idx + 1) % 4
                l_pred = it.answer_idx if (idx % 4 == 1) else (it.answer_idx + 2) % 4
            row = {
                "case_id": it.case_id,
                "root_id": it.root_id,
                "family": it.family,
                "answer_idx": it.answer_idx,
                "window": [12, 15],
                "base_pred_idx": b_pred,
                "base_correct": int(b_pred == it.answer_idx),
                "base_margin": 0.5,
                "base_layer_visits": 28,
                "arms": {
                    "euler_win_k2": {
                        "pred_idx": l_pred,
                        "correct": int(l_pred == it.answer_idx),
                        "window_layers": 8,
                    }
                },
            }
            f.write(json.dumps(row) + "\n")

    rec = run_tracefixer_demo(jsonl, ["euler_win_k2"], tmp_path)
    # Unconditional loop suffers regressions; TraceFixer verified controller suffers ZERO regressions and keeps repairs!
    assert rec["controllers"]["unconditional_loop"]["n10_regressions"] > 0
    assert rec["controllers"]["tracefixer_single_arm"]["n10_regressions"] == 0
    assert rec["controllers"]["tracefixer_single_arm"]["n01_repairs"] > 0
    assert rec["controllers"]["tracefixer_single_arm"]["final_acc"] > rec["controllers"]["baseline_k1"]["final_acc"]
