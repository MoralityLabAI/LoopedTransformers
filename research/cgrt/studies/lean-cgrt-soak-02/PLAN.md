# LEAN-CGRT-SOAK-02: Compact Proof Specialists (Preregistered Plan)

Status: **PLAN (frozen before training)**  
Base canonical trainer: `MoralityLabAI/LoopedTransformers @ 47c7b70d253388e5331cae42bef77bf92ffc7e34` (`research/lean_cgrt_hrm400/`)  
Rule: **Reuse native `lcgrt`, `ppt_gym`, and `lcgrt.certify`; zero forked trainer.**

## 1. Hypothesis & Prior

**Prior (`research/lean_cgrt_hrm400/LOCAL_SCALING_RESULTS.md` @ `47c7b70d`):**
- On `lcgrt-v1`, original holdouts saturated (`test_id`, `test_depth`, `test_family`, `test_reason` >= 93–100%). Only `test_mirror` discriminated methods.
- Two-clock HRM did not reliably beat parameter-matched flat graph transformer (S: 46.3 ± 17.5 vs 65.3 ± 18.3 at b1, 3 seeds; level at b2).
- Cross-context CGRT branching cost ~4x model FLOPs without beating single-context `best` at matched Lean calls (3/3 runs worse at b1, level at b2); shuffling branch scores collapsed search to ~3%.
- Single-clock tied loop gained +16.4 pp with extra test-time iterations on mirror problems (1 seed).

**Question:** Does training compact native specialists (100K / 1M / 5M) from scratch on the **same verified, multi-domain Lean corpus assembled for `INKY-MATH-SOAK-01`** — enriched with proof-state transitions, useful alternative tactics, failed branches, and valid counterexamples — change either finding? We test this without assuming a positive result.

## 2. Corpus & Splits (Synced with `INKY-MATH-SOAK-01`)

Ingested read-only from the frozen `INKY-MATH-SOAK-01` manifest plus pinned source repositories:
- `EvalMath main @ bd20746c70029cd550092ac7d18a41be8b2d9094`
- `TheySing #1 (P1–P8) @ 5a2007fef8f6a86b7822e74442e679de1b1a4b31` (formally proved arithmetic/combinatorial core in standalone Lean 4.19.0; empirical/withdrawn claims explicitly excluded and documented)
- `EvalMath #160 (UGCS-04) @ 58684bc5e7fdb188fde2a7740a2ed65c0d3ae659`
- `EvalMath #159 (SBC-01) @ 32aa19344146ef9606be9ac014b223a53c09f7ea`
- `EvalMath #82 (RH recurrence gym) @ 3dc8c17b7dced63739d5d7bbf6f2878cda51b91b`
- Additional verified lemmas from local math repos as resolved by the `INKY-MATH-SOAK-01` manifest (`BPD`, `HybridTRMLDT`, `Spiral`, `Compactification-Theory`, `MathCan`, `TwinGoldFqt`, `PQSB-lean`).
- **Missing/unfilled Prime-hub translations** (e.g., unfilled `UGCS-ENV` Lean placeholders audited by `INKY-MATH-SOAK-01`) are logged explicitly as unproved/missing and NEVER counted as solved or ingested into training.

**Three aligned views materialized under `LCGRT_WORK_ROOT/data/`:**
1. `soak02-tlm` (native `lcgrt.tactic_lm` format): real Lean `goals_before -> tactic` transitions with `checker="certified"`, kernel-verified axioms subset of `{propext, Classical.choice, Quot.sound}`, zero `sorry`/`admit`/`unsafe`/`native_decide`.
2. `soak02-graph` (native `lcgrt.dataset` / `lcgrt.packed` format): real theorem dependency-closure proof graphs lifted from verified corpus theorems (preserving implication structure, hypotheses, multi-shortest alternative derivations, dead/deep/cycle decoys, and mirror decoys), **standalone-compiled and axiom-audited (`axioms = []`) by `lgym.exe` + `lcgrt.certify` in Lean 4.19.0**.
3. `soak02-ppt` (native `ppt_gym.core` typed-workspace format): public Lean goal packets paired with candidate tactic menus containing gold tactics (`1`), useful alternatives (`1`), Lean-rejected failed tactics (`0`), and counterexample refutations (`0`).

**Split & anti-leakage rules:**
- Split strictly by **theorem family and dependency closure** (no theorem or lemma dependency crosses train/val/test).
- **Never train on historic sealed cohorts** (`lcgrt-v1` / `lcgrt-mirror` test splits, `EvalMath/fixtures/bpd_lean_curriculum_v2/test*`, or any sealed `INKY-MATH-SOAK-01` cohort).
- Record **distinct corpus tokens** and **repeated exposure tokens** separately in every metrics receipt.

## 3. Scale Ladder & Parameter-Matched Architectures

| Scale | ProofNet (`lcgrt.model`: `flat` / `loop` / `hrm`) | PPT (`ppt_gym.core`: `plan a` / `plan b`) | TacticLM (`lcgrt.tactic_lm`: `flat` / `loop` / `hrm`) |
|---|---|---|---|
| **~100K** | `flat w=32` (105,762) / `loop w=80` (98,922) / `hrm w=52` (98,115) | `PPT-a w=72` (103,611) / `PPT-b w=44` (103,315) | `flat w=30` (102,065) / `loop w=50` (101,495) / `hrm w=34` (98,569) |
| **~1M** | `flat w=100` (1,003,022) / `loop w=256` (992,298) / `hrm w=168` (998,971) | `PPT-a w=216` (995,547) / `PPT-b w=124` (994,483) | `flat w=84` (1,016,375) / `loop w=152` (1,005,107) / `hrm w=100` (1,011,087) |
| **~5M** | `flat w=224` (4,996,514) / `loop w=576` (4,997,458) / `hrm w=376` (4,973,059) | `PPT-a w=496` (5,063,667) / `PPT-b w=280` (4,953,763) | `flat w=228` (4,977,607) / `loop w=440` (4,990,451) / `hrm w=280` (5,041,291) |

**Token-exposure ladder:**
- Measure learning curves at **10×** and **100×** parameter-count training-token exposure where CPU-feasible:
  - 100K: `1M` (`10×`) and `10M` (`100×`) tokens (all architectures).
  - 1M: `10M` (`10×`) pilot; deepen to `100M` (`100×`) only if learning signal clears random/untrained baseline and budget remains feasible.
  - 5M: `50M` (`10×`) pilot only after 1M shows clear learning signal; deepen to `500M` only if CPU throughput makes it feasible (otherwise explicitly record unrun boundary with measured tok/s).
- **Pilot-gating rule:** Every run records loss, held-out val top-1 / choice-state accuracy / bits-per-byte vs step 0. Do not deepen a flat/diverging curve.

## 4. Two-Stage Evaluation & Controls

1. **Stage 1 — Proof prediction qualification** (no search yet):
   - `ProofNet`: `val` and held-out `test_family` / `test_mirror_deep` choice-state top-1 accuracy and atom provability accuracy.
   - `TacticLM`: held-out `val` / `test_family` bits-per-byte, exact-match tactic accuracy, and Lean-checked single-step closure.
   - `PPT-A / PPT-B`: held-out ranking top-1, AUROC, and negative/counterexample rejection rate.
2. **Stage 2 — Certified search & controls** (on `soak02-graph` via `lgym.exe` + `lcgrt.certify`):
   - Policies: `best` (single-context best-first), `cgrt` (multi-context T, 2T, hide-history with train-fitted `lcgrt.branch` scorer), `cgrt_shuf` (shuffled sibling branch scores), `dfs`, `bfs`, `random_dfs`, and **exact symbolic AND/OR solver** (`lcgrt.extract.solve`).
   - Budgets: `b1 = shortest + 1`, `b2 = 2 * shortest`, `b4 = 4 * shortest + 4`, plus **matched model GFLOPs** and **wall seconds**.
   - **Test-time compute sweep** for tied loops (`loop` and `hrm`) at `T`, `2T`, `4T`.
   - **Promotion gate:** Independently compiled Lean proof completion (`axioms = []`, zero `sorry`/`admit`) on unsaturated held-out theorem families, **3 seeds (17, 29, 43)** on finalists, paired theorem/family bootstrap 95% CIs (no pseudoreplication across steps of the same theorem).
   - Report full **Pareto frontier** (proof yield, parameters, peak commit/resident RAM, model GFLOPs, Lean calls, wall seconds), including negative results.

## 5. Resource Limits & Reproducibility

- CPU-only (`torch` CPU build, `CUDA_VISIBLE_DEVICES=""`), **hard 5 GiB Windows Job Object commit cap** (`lcgrt.ramcap.Job(parse_size("5G"), priority="idle")`), **idle priority**, `2–4` threads max so active host GPU/NPU/CPU sessions keep priority.
- Atomic SHA-256-verified restartable checkpoints (`latest.pt` / `lkg.pt` + `.json` sidecars) stored outside git under `LCGRT_WORK_ROOT/runs/soak02/`.
- Zero Silico, zero paid APIs, zero GPU leases.
- Heavy binaries/checkpoints stay outside git; commit manifests, scripts, SHA-256 hashes, certified summary receipts, and `RESULTS.md` in a draft PR.
