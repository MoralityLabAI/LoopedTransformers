# BD-COMPACT-01: Darboux-Style Loop Compression

**Verdict (mixed — theory confirmed, linear win with state weighting, nonlinear zero-shot rejected):**
1. **Lean 4.35.0 proof (`PASS`, 0 sorry, 0 warnings):** Rectangular factor identity $A(BA + \lambda I_n) = (AB + \lambda I_m)A$, finite-horizon power/polynomial intertwining, readout condition, constructive bijection of ALL nonzero generalized eigenspaces ($\mu \neq 0$ / $\mu \neq \lambda$), and six exact `Int` witnesses separating spectrum from zero modes, nonnormal transient growth, readout blind spots, activation non-commutation, and nonlinear divergence. See [DarbouxIdentity.lean](DarbouxIdentity.lean), [PROOFS.md](PROOFS.md), and [receipts/lean_audit.txt](receipts/lean_audit.txt).
2. **Controlled `nonnormal_linear` regime (`n=32`, `ρ=0.9920`, `max_{t≤32} ‖W^t‖₂ = 28.82`, 5 seeds):**
   - **Isotropic Darboux (`A, B, λ*`) dominates `svd_zero_shot` (`λ=0`) at every width:** e.g. at `m=12`, `logit_rmse_long` drops `116.18 → 6.72` (`Δ = -109.47 [-114.48, -105.43]`) and `tr_max32` drops `5,235.7 → 69.18` (`76×` safer). At `m=24`, Darboux hits `0.0001`.
   - **State-weighted Darboux (`||(J - (BA+λI))Σ_H^{1/2}||_F^2`, exact same intertwining algebra) solves nonnormal shear and matches/beats `pca_state_zero_shot`:** `m=8`: `4.8773` vs `5.5767` (`Δ = -0.6994 [-0.8306, -0.5676]`, `tr_max32 = 6.42` vs `61.59`); `m=12`: `0.0005` vs `0.0039` (`Δ = -0.0033 [-0.0037, -0.0030]`, `traj_long = 0.0000`, `rec_long = 1.000`, `dec_long = 0.0000`).
   - All gradient-trained baselines fit only on `T ≤ 10` (`ordinary_distill`, `learned_bottleneck`, `svd_ft`, `darboux_ft`) suffer worse unseen-depth drift than `darboux_weighted_zs` and `pca_state_zero_shot`.
3. **Competent `nonlinear_ffn_res` regime (`5/5` seeds `id_prim = 0.982–0.994`, `long_rec = 0.961–0.988`, `j_disp = 0.443–0.494`):**
   - **Zero-shot linear/Jacobian compression fails (`id_prim = 0.003–0.037`, `long_prim = 0.003–0.018`)**, even when linear spectral residual `spec_nz` is small (`darboux_lin_op`: `0.0613–0.1510`). Measured `nl_comm = 0.118–0.314` and `j_disp = 0.443–0.494` break linear intertwining; ridge `L_override` projection also destabilizes student `tanh` gain (`darboux_zero_shot` `tr_max32` reached `1.96e29` at `m=8`).
   - **After matched fine-tuning (`1,200` steps):** `darboux_weighted_ft` modestly beats `ordinary_distill` on `long_prim` at `m=16` (`+0.0184 [+0.0059, +0.0340]`) and `m=20` (`+0.0148 [+0.0023, +0.0274]`), and `darboux_ft` attains the highest retained `long_rec` (`0.816` at `m=16`, `0.850` at `m=24`). However, **`pca_ft` and `svd_ft` beat `darboux_ft` on `primary_exact` at `m=24`** (`0.063`/`0.062` vs `0.025` `long`; `0.282`/`0.241` vs `0.073` `id`). Overall, `m ≤ 24` remains far below teacher exact accuracy (`0.988` `id`, `0.597` `long`) — **nonlinear loop compression is not solved by local-Jacobian spectrum matching.**
4. **Spectrum ≠ stability or function (verified both in Lean and numerically):**
   - Rotating a Darboux gauge with `κ(G) = 1 → 100` (`m=16`) preserves eigenvalues to `max |Δλ| = 2.49e-14` while inflating `tr_max32` `12.8×` (`63.25 → 810.94`), `κ(V)` `25×` (`5.25 → 131.84`), and worst-case `fp32` drift `36×` (`9.05e-5 → 3.25e-3`).

## Pinned Upstream References
- **Astra KdV-07:** `MoralityLabAI/RSITopology @ b2bc6bfff489c2cb32d8029b6f3cef705a17e407` (`research/kdv-holonomy-01/fixed/README.md`)
- **`FixedKP.lean`:** `MoralityLabAI/RSITopology @ b2bc6bfff489c2cb32d8029b6f3cef705a17e407` (`research/kdv-holonomy-01/FixedKP.lean`)
- **`Lean-CGRT-SOAK-02`:** `MoralityLabAI/LoopedTransformers @ 4ae41fdca531cf54483dea8d97f31a11efe2c77e`

## Headline Slice (`m = 12` linear, `m = 24` nonlinear; full tables in [receipts/pareto_tables.md](receipts/pareto_tables.md))

### `nonnormal_linear` (`m = 12`, 5-seed mean, unseen `T ∈ {12,16,24,32}`)
| Arm | Params | FLOPs/step | `lam` | `spec_nz` | `tr_max32` | `logit_long` | `rec_long` | `dec_long` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `darboux_weighted_zs` | 369 | 492 | 0.319 | 0.2322 | 28.82 | **0.0005** | **1.000** | **0.0000** |
| `pca_state_zero_shot` | 369 | 492 | 0.000 | 0.0845 | 28.82 | 0.0039 | **1.000** | 0.0001 |
| `pca_ft` | 369 | 492 | 0.000 | 0.1513 | 28.34 | 0.0855 | **1.000** | 0.0003 |
| `darboux_ft` | 369 | 492 | 0.248 | 0.3562 | 25.80 | 2.9424 | 0.917 | 3.3177 |
| `darboux_zero_shot` | 369 | 492 | 0.248 | 0.4036 | 69.18 | 6.7194 | **1.000** | 1.1807 |
| `darboux_badgauge_ctrl` | 369 | 492 | 0.248 | 0.4036 | 371.88 | 6.7194 | **1.000** | 1.1807 |
| `ordinary_distill` | 369 | 492 | 0.000 | 1.2200 | 57.30 | 7.0792 | 0.508 | 2.0087 |
| `svd_ft` | 369 | 492 | 0.000 | 0.2823 | 261.21 | 14.0754 | 0.913 | 3.5860 |
| `svd_zero_shot` | 369 | 492 | 0.000 | 0.4536 | 5,235.7 | 116.1845 | **1.000** | 23.8985 |
| `learned_bottleneck` (`r=1` floor) | 649 | 672 | 0.000 | 0.9653 | 27,889.7 | 1,281.2 | 0.248 | 42.8953 |

### `nonlinear_ffn_res` (`m = 24`, 5-seed mean, unseen `T ∈ {12,16,24,32}`)
| Arm | Params | FLOPs/step | `lam` | `spec_nz` | `nl_comm` | `tr_max32` | `id` prim | `mid` prim | `long` prim | `long` rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pca_ft` | 1,843 | 2,784 | 0.000 | 0.8913 | 0.121 | 16.00 | **0.282** | **0.246** | **0.063** | 0.744 |
| `svd_ft` | 1,843 | 2,784 | 0.000 | 0.7116 | 0.120 | 22.57 | 0.241 | 0.227 | 0.062 | 0.748 |
| `darboux_weighted_ft` | 1,843 | 2,784 | 1.002 | 0.3731 | 0.120 | 11.27 | 0.147 | 0.105 | 0.032 | 0.782 |
| `darboux_ft` | 1,843 | 2,784 | 0.928 | 0.3142 | 0.156 | 25.69 | 0.073 | 0.073 | 0.025 | **0.850** |
| `ordinary_distill` | 1,843 | 2,784 | 0.000 | 0.9002 | — | 24.68 | 0.070 | 0.053 | 0.016 | 0.672 |
| `learned_bottleneck` | 1,868 | 2,546 | 0.000 | 0.3371 | — | 36.02 | 0.044 | 0.040 | 0.015 | 0.668 |
| `pca_state_zero_shot` | 1,843 | 2,784 | 0.000 | 1.4618 | 0.121 | 3.10 | 0.025 | 0.022 | 0.018 | 0.612 |
| `svd_zero_shot` | 1,843 | 2,784 | 0.000 | 0.6323 | 0.120 | 10.00 | 0.037 | 0.034 | 0.008 | 0.516 |
| `darboux_lin_op` | 1,267 | 1,560 | 0.928 | 0.0662 | 0.156 | 5.37 | 0.015 | 0.013 | 0.006 | 0.656 |
| `darboux_weighted_zs` | 1,843 | 2,784 | 1.002 | 0.5476 | 0.120 | 1.99 | 0.009 | 0.009 | 0.005 | 0.272 |
| `darboux_zero_shot` | 1,843 | 2,784 | 0.928 | 0.5558 | 0.156 | 5.28 | 0.005 | 0.007 | 0.005 | 0.207 |

*(Note: Seed `0` nonlinear teacher hit `id_prim=0.982`, `fsm/accum/recall mid=1.000`, `mod8 mid=0.984`, yet `parity mid=0.542` — an odd-depth parity shortcut despite `{1,2}` in curriculum. All receipts total `<1.4 MB` and are stored directly in `receipts/`.)*

## Files & Replay Commands (CPU-only, `$0.00`)
- [PROOFS.md](PROOFS.md) · [PLAN.md](PLAN.md) · [DarbouxIdentity.lean](DarbouxIdentity.lean) · [verify_lean.py](verify_lean.py)
- [tasks.py](tasks.py) · [models.py](models.py) · [darboux_fit.py](darboux_fit.py) · [run_bd_compact_01.py](run_bd_compact_01.py) · [analyze_bd_compact_01.py](analyze_bd_compact_01.py)
- Receipts: [lean_audit.txt](receipts/lean_audit.txt) · [pareto_tables.md](receipts/pareto_tables.md) · [results_summary.json](receipts/results_summary.json) · [results_raw.json](receipts/results_raw.json)

```sh
python research/bd_compact_01/verify_lean.py
pytest -q research/bd_compact_01/tests/test_bd_compact_01.py
python -u research/bd_compact_01/run_bd_compact_01.py --seeds 5 --teacher-steps 3000 --nl-ft-steps 1200 --lin-ft-steps 800
python research/bd_compact_01/analyze_bd_compact_01.py
```
