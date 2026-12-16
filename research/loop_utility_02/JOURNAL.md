# LOOP-UTILITY-02 Research Journal

Chronological engineering and scientific log for `LOOP-UTILITY-02: Certified Proposal Search` on branch `research/loop-utility-02` (starting commit `8177bc87d3bca39c0bd82387267847a3eedd27f6`, Draft PR `#503`).

---

## Entry 1 — Environment Inspection, Isolated Worktree & Baseline Audit
- Created clean isolated git worktree at `E:\loop-utility-02` on branch `research/loop-utility-02` (never touching `C:\projects\LoopedTransformers` `main` or `E:\loop-utility-01`).
- Audited local hardware and pinned assets:
  - GPU: NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` VRAM, idle `177 MiB / 4,096 MiB, 0%` util). No RTX 5080 on host; all GPU work cleanly bounded to 4 GB BF16.
  - Python venv: `D:\venvs\jrpg-voice\Scripts\python.exe` (PyTorch `2.7.1+cu126`, Transformers `5.2.0`, SciPy HiGHS MILP, NumPy, scikit-learn, pytest).
  - Lean 4.36.0 toolchain: `E:\elan\toolchains\leanprover--lean4---v4.36.0\bin\lean.exe`.
  - Pinned local checkpoints: `Qwen3-0.6B`, `Basil-1B` (`4a6f256d...`), and `Basil-1B-TSD` (`d7b35d41...`).
- Audited existing `docs/lsa_certificate_search_v0.md`, `research/loop_utility_02/finite_receipt.json`, `research/loop_utility_01/REPORT.md`, `PUBLICATION_SCOPE.md`, and EvalMath `preflight.py` / FSI-01 protocols.

## Entry 2 — Phase A: Mathematical Qualification, Lean 4 Formalization & LSA-02CSP Extension
- **Commit:** `a6b37b2e54cd1415f0fe9e63f154d4ea5bc0a0fc` (pushed to `origin/research/loop-utility-02`).
- Extended `lsa/certificate_search.py` (strictly additive; `tests/test_lsa_canonical.py` verified `2 passed`, canonical hashes unchanged) with `Verdict`, `TerminalStatus`, `SpecIdentity`, `ProposalActionSpec`, `SearchBudget`, `SearchContract`, `monitorability_coefficient`, and `FiniteSearchBellmanMDP`.
- Wrote and compiled `research/loop_utility_02/lean/LoopUtility02.lean` under Lean 4.36.0 core `Init` only (`LEAN_EXIT=0`, `1.67s`, `0` warnings, `0` errors, `0` `sorry`, `0` custom axioms via `#print axioms` audit):
  - 13 machine-checked theorems covering: sound acceptance cascade, resource conservation, baseline preservation under complete checker acceptance, incomplete-verifier abstention obstruction, definitive-`REJECT` no-refund dedup vs `UNKNOWN` non-caching, Smith's rule ($p_a/c_a$) optimal ordering under independent successes, exact correlated-success greedy counterexample ($V^* = 69/80 > V_{\text{greedy}} = 39/80$, 0 axioms), binding-budget greedy counterexample (0 axioms), value of conditional history information, marginal switch vs resample inequality, monitorability coefficient bounds, finite-budget Bellman optimality, and exact dyadic RK2 Lipschitz counterexample (0 axioms).
- Built `exact_preflight_py.py` replaying the committed finite witness identically (`150` graphs, `6,519` graph checks, `1,092` subset-sum instances, `14,928` subset checks, `243` cascade histories, `105` accepted, `UNKNOWN` retry, `REJECT` no-refund dedup, exact RK2 counterexample, plus 24-permutation Smith's rule & Bellman DP checks; `PASS`, `SHA256: 7ae4b147...`).
- Encountered and resolved two technical gotchas: avoided non-Init `by_contra` / deprecated `if_pos` in Lean 4.36.0 core `Init`, and wrote `.lean` files via Python UTF-8 (avoiding PowerShell 5.1 UTF-8 BOM failure at `1:0`).

## Entry 3 — Phases B & C: 6-Family Certificate-Search Gym & CPU Asymmetry Audit
- **Commit:** `060a1ee8f5f4f39bf6e17f7c002ff387d0c9a936` (pushed to `origin/research/loop-utility-02`).
- Built modular auditable gym (`research/loop_utility_02/gym/`) covering 6 families (`graph_coloring`, `subset_sum`, `exact_cover`, `constrained_scheduling`, `synthetic_sat`, `lean_proofs`), each with `small`/`medium`/`hard`/`unsat` tiers, zero planted-solution leakage, strictly inert checkers (including Lean 4 pre-kernel sanitizer + `#print axioms` audit), and strong conventional baselines (DSATUR + symmetry breaking, HiGHS C++ MILP, Bitset DP, Meet-in-the-Middle, Knuth Algorithm X with MRV bitmasks, forward-checking MRV CP, DPLL-MOM, WalkSAT, Lean native tactic portfolio, and verifier-only enumeration).
- Executed full CPU asymmetry audit (`run_asymmetry_audit.py` → `receipts/phase_c_asymmetry_audit.json`) measuring $\Gamma(x) = C_{\text{construction}}(x)/C_{\text{verification}}(x)$ across all 6 families + scaling-cliff probes (`graph_coloring cliff_n75`, `synthetic_sat cliff_n100`):
  - **Retired as conventional-dominant (negative receipts preserved):**
    - `graph_coloring`: DSATUR solves `100%` through `n=75, m=178` in `0.12–5.54 ms` ($\Gamma = 300$).
    - `exact_cover`: Algorithm X solves `100%` through `U=45, m=165` in `0.13–9.49 ms` ($\Gamma = 972$).
    - `constrained_scheduling`: CP-MRV / HiGHS solve `100%` through `n=24, M=3` in `1.01–25.78 ms` ($\Gamma = 820$).
    - `synthetic_sat`: WalkSAT/DPLL/HiGHS solve `100%` through `n=52` in `0.11–4.60 ms`, and WalkSAT solves `80%` at unplanted phase-transition `n=100, m=426` in `9.47 ms`.
  - **Advanced to Phase D:**
    - `subset_sum`: `medium (n=24, 24-bit)` defeats Bitset DP, MitM takes `49.05 ms` vs `0.0054 ms` check → **$\Gamma = 9,155$**; `hard (n=40, 32-bit)` reaches `100%` conventional timeout at `1000 ms` → **$\Gamma > 67,114$**.
    - `lean_proofs`: Conventional `lean_tactics` solves `100%` (`small`), `66.7%` (`medium`), and only `33.3%` (`hard`), leaving real headroom above symbolic baselines, though warm `lean.exe` checking costs `~665–950 ms`/call (`23.5s` cold after disk sleep).
    - Retained `graph_coloring small (n=7)` and `subset_sum small (n=8)` in Phase D strictly as competence-floor crossover probes.

## Entry 4 — Phase E Controller, Inert Parsers & CPU Qualification Suite
- **Commit:** `cdcc9164008330704566888127bfa49aece32a66` (pushed to `origin/research/loop-utility-02`).
- Implemented `parsers.py` (strictly inert, no `eval`/`exec`, later refined to strip standalone leading `by` lines in Lean proofs) and `controller.py` (`BoundedSearchController` implementing `C_search = (P, V, Q, H, B, T)` with 3 orthogonal clocks `(t_rec, t_obs, t_ver)`, hard multi-resource + live wall-clock watchdog budgets, no-refund accounting, full-identity `REJECT` dedup, non-cached `UNKNOWN` retryability, and strict `baseline_diagnostic` vs `CERTIFIED` authority separation).
- Passed `tests/test_lu02_all.py` + `tests/test_lsa_canonical.py` (`7 passed in 2.29s`).

## Entry 5 — Phase D Live GPU Qualification & Tournament Execution
- Built `neural_proposers.py` (native BF16 `QwenRecurrentProposer` with window-scoped KV-cache snapshot/restore transactions, pure-PyTorch `BasilRecurrentProposer` bypassing Triton-only `basil_infer/__init__.py` while preserving FP32 `rotary_emb.inv_freq` and schedule-aligned `X0KVCache` for `K in {1, 2, 4}`, and strictly generic/leak-free `hybrid_local_repair`).
- Ran live GPU parity & timing smoke tests before tournament launch:
  - Caught and fixed three subtle engineering bugs during smoke testing: (1) Transformers 5.2.0 `DynamicLayer` prefill rollback (`type(layer)()` reset on step-0 rollback), (2) example-parroting where `0.6B` models copied inline `, e.g. [0, 2, 5]` verbatim from prompts (fixed in `format_cert_prompt` without mutating gym instances), and (3) Basil forced multi-token commit collapse fixed via native Entropy-Bound (`eb_accept_mask`, $\gamma = 0.35$) parallel denoising + adaptive 2-block completion.
  - Qualified `Qwen3-0.6B` `K=1` wrapper parity (`passed=True`, `max_native_abs_diff = 0.0625 <= 0.15` BF16 1-ULP, `kv_length_exact = True`).
- Constructed fresh 56-root independent tournament cohort (`COHORT_SEED = 20269001`, zero overlap with Phase C or sealed ARG-03: `50` satisfiable + `6` UNSAT safety controls; hard wall budgets `6,000 ms` on `graph_coloring`/`subset_sum` and `8,000 ms` on `lean_proofs`).
- Completed live execution lanes on RTX 3050 + CPU:
  - **Lane 1 (`conventional`, Arm A):** `94` rows in `70.7s` (`A_best_conventional`: `44/50 = 88.0%`, `0/6` UNSAT FP, median TTFV `0.3 ms`, mean wall `1,169.6 ms`, `0 MiB` VRAM).
  - **Lane 2 (`qwen`, `Qwen3-0.6B-BF16`, Arms B, C, D, F, G):** `280` live rows in `1,595.9s` (`26.6 min`), peak VRAM `1,592 MiB`, `0/6` UNSAT FP. Pure neural & training-free recurrence arms (`B`, `C`, `D`, `F`) all scored **`0/50 (0.0%)`**; neural-first `G_qwen_hybrid` scored `36/50 (72.0%)` solely from symbolic repair, losing `-16.0 pp` (`p = 0.0078`) and costing `+314.1%` more wall time than `A_best_conventional`.
  - **Lane 3 (`basil`, `Basil-1B-BF16`, Arms E `K=1,2,4`, E-resample, F-cascade):** `280` live rows in `996.1s` (`16.6 min`), peak VRAM `2,230 MiB`, `0/6` UNSAT FP. `E_basil_k1`, `E_basil_k2`, `E_basil_k4`, and `F_basil_cascade` scored `0/50 (0.0%)`; `E_basil_k4_resample` scored `1/50 (2.0%)` (1 certified `n=7` graph coloring at `K=4`, plus 8 schema-valid edge-conflict colorings showing native `K=4` improved schema formation over `K=1, 2` while remaining far below DSATUR `16/16` in `0.18 ms`).
  - **Lane 4 (`basil_tsd`, `Basil-1B-TSD-BF16`, Arms E `K=1,2,4`, E-resample, F-cascade):** `280` live rows in `1,043.5s` (`17.4 min`, including `88.7s` cold HDD load), peak VRAM `2,230 MiB`, `0/6` UNSAT FP. Scored `0/50 (0.0%)` verified solves across all 5 arms (`12` definitive-`REJECT` dedup hits in `F_basil_tsd_cascade`), **but revealed a striking mechanistic scaling effect**: native depth `K=1 -> K=4` boosted schema-valid 3-colorings from `0/16 (0.0%)` to `15/16 (93.8%)`, valid distinct-index subset lists from `9/18 (50.0%)` to `14/18 (77.8%)`, and clean non-forbidden Lean tactics from `5/16 (31.3%)` to `13/16 (81.3%)`.

## Entry 6 — Phase E Statistical/Monitorability Analysis, EvalMath/FSI-01 Gating & Phase F Closure
- Executed `analyze_lu02_tournament.py` across all `934` live rows (`receipts/phase_d_e_analysis.json`):
  - Every pure neural/recurrent contrast failed the Provisional Development Advancement Gate (`+5 pp` or `>=20%` cost reduction at matched coverage).
  - Neural-first `G_qwen_hybrid` (`36/50 = 72.0%`) was strictly dominated by `A_best_conventional` (`44/50 = 88.0%`, `-16.0 pp`, exact McNemar `p = 0.0078`, `+314.1%` wall cost).
  - Phase E Monitorability $\mathfrak{M}_\lambda(Z)$: `V_oracle = V_static = 0` on all 5 pure neural escalation pairs ($\mathfrak{M}_\lambda = \bot$); `M_insample = 0.0, M_heldout = 0.0` (5-fold CV) on `G_qwen_hybrid` over `B_qwen_k1_single`.
  - EvalMath `preflight.py --report --strict` returned `NO_POSITIVE_PILOT_SIGNAL` / `BLOCKED` / `REDESIGN_INTERVENTION` on all 6 primary contrasts (`receipts/evalmath_preflight_*.json`), and `evalmath_fsi_gate.py` scored all 6 pairs with hashed development receipts (`receipts/fsi_report_*.json`).
- Finalized `TRACEFIXER_CONTRACT.md`, `REPORT.md`, and updated `README.md` with full tables, claim-level evidence classifications, actual compute receipts, and recommendations for TraceFixer (symbolic-first routing + inert contract) and DataGoblin (verifier-conditioned refinement, diversity objectives, solver-state supervision).
- Closed the unguided frozen/general-SFT `0.6B–1B` proposal-search experimental branch with zero confirmation spend.

