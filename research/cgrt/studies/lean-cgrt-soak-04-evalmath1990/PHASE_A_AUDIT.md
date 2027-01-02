# Phase A Forensic Audit — EvalMath 1,990 Lean 4.35.0 Sweep (`LEAN-CGRT-SOAK-04`)

Source report pin: `MoralityLabAI/EvalMath@0c2d976f05562368c7a7e11204d91dbe9711d0b6` (`REPORT_lean_formalization_sweep.md` only; actual 1,990 `.lean` sources recovered locally and staged in `lean_corpus_sweep_1990/sources/` minus 1 `PRIVATE` file).

Related pipeline pins (NOT rebuilt or duplicated):
- **SOAK-02 (#515):** `MoralityLabAI/LoopedTransformers@4ae41fdca531cf54483dea8d97f31a11efe2c77e`
- **SOAK-03 (#516):** `MoralityLabAI/LoopedTransformers@2ba92acde894d7c65bbb19d916144c2dac43c7ab` (`soak03-real-tlm` non-`4.19.0` lane reused)
- **Scale 1M–200M (#518):** `MoralityLabAI/LoopedTransformers@863403c1e9280b5ff96aa2a2c9e27e8455ed17ab` (166M-token corpus & checkpoints evaluated zero-shot, NOT retrained)
- **Canonical trainer:** `MoralityLabAI/LoopedTransformers@47c7b70d253388e5331cae42bef77bf92ffc7e34`

## 1. Independent Kernel Recheck (`Lean 4.35.0 --trust=0`)

| Metric | Value |
|---|---|
| Total `.lean` files recovered | **1990** (857,214 bytes) |
| Kernel pass / fail (`--trust=0`) | **1990 / 0** (776.01 s) |
| Real `sorry` / `admit` files | **0** (1 comment-only mention in `primeintellect_numina.lean`) |
| `native_decide` / `unsafe` / `axiom` declarations | **0 / 0 / 0** |
| Imports | **0** (self-contained Init only) |
| `theorem` / `lemma` declarations | **0** |
| `example` declarations | **4981** (recorded proof bodies: **4981/4981** = **100.0%** bare `by decide`) |
| `def` declarations | **3592** |

### Raw `example` Proof Bodies (Constant-Policy Saturation Audit)

| Proof body | Count |
|---|---|
| `decide` | 4981 |

> **Finding:** Naive training on the raw 1,990 files collapses to a constant `"decide"` policy because there are `0` `theorem`/`lemma` declarations and **all 4,981 / 4,981** `example` declarations are single-line `by decide` checks. (In the derived multi-step synthesis pass, all 40 accepted files came from the first ~80 unique ASTs sorted alphabetically; the later 54 ASTs yielded 0 additional accepted proofs within `-DmaxHeartbeats=40000` / `timeout=40s` or had non-`Int`/`Bool` signatures.)

## 2. Deduplication & Boilerplate Collapse

| Distinct unit | Count |
|---|---|
| Unique file SHA-256 | 1990 |
| Unique normalized AST | **184** |
| Unique proof skeleton | **172** |
| Unique owner prefixes | 815 |

### Top 10 Normalized AST Clusters

| AST SHA-16 | Files | Share |
|---|---|---|
| `b9cad03cf5c98824` | 1426 | 71.7% |
| `167da62ed924e01d` | 141 | 7.1% |
| `6c7051d2eec40399` | 98 | 4.9% |
| `c1645e8acd2e7ef0` | 38 | 1.9% |
| `384ea17bd7bab69c` | 32 | 1.6% |
| `7d1e497f7905a99e` | 28 | 1.4% |
| `423b6da94aba18b2` | 17 | 0.9% |
| `f7c38480ffc8bc43` | 12 | 0.6% |
| `d08af253469f1811` | 7 | 0.4% |
| `700edb7b98f7ee5f` | 6 | 0.3% |

The single largest cluster (`b9cad03cf5c98824`, `c_bp (ok : Bool) : Int := if ok then 10000 else 0`) accounts for **1,426 / 1,990 (71.7%)** files.

## 3. Declaration Tier Classification

| Tier | Files | Share |
|---|---|---|
| `executable_boolean_template` | 957 | 48.1% |
| `opaque_bool_channel_template` | 475 | 23.9% |
| `opaque_external_interface` | 324 | 16.3% |
| `executable_boolean_obligation` | 144 | 7.2% |
| `staged_numeric_wrapper` | 88 | 4.4% |
| `degenerate_constant` | 1 | 0.1% |
| `mixed_boolean_and_staged_wrapper` | 1 | 0.1% |

## 4. `env_analyses` Availability & Visibility Audit

- Analysis markdown files audited: **2192** (1989 citing `lean_corpus/`)
- Mentions `UNAVAILABLE`: **460**
- Mentions `no-reward` / `no reward`: **227**
- Visibility (`envlean.json`): `PUBLIC=36`, `PRIVATE=1`, `UNKNOWN=1953`
- **Public staging:** **1989 / 1,990** `.lean` files staged in `lean_corpus_sweep_1990/sources/`. Excluded private file (SHA-256 logged in `CORPUS_MANIFEST.json`, source withheld): `moralitylab_pairwise_judge_prefclean.lean`.

## 5. Derived Quantified Multi-Step Theorem Corpus (`Lean 4.35.0 --trust=0`)

To extract genuine multi-step proof supervision (not `by decide` regression), we split the **unique obligation ASTs** by **owner prefix BEFORE augmentation**, synthesized quantified properties (`nonneg`, `le_10000`, `idemp`, `mono`, `bool_range`, `bool_or`, `pos_nonneg`, `le_10000_pos`), verified every file independently with `lean.exe --trust=0` + `#print axioms`, and traced InfoTree intermediate goals and negative tactic steps via `prove_4.35.0`.

| Metric | Value |
|---|---|
| Derived verified theorems | **146** (`train=88`, `val=10`, `sealed_eval=48`) |
| Sealed evaluation cohort | **13 files / 48 theorems** (manifest SHA-256: `839df0459d8c03d8...`) |
| Owner / AST overlap (`sealed_eval` vs `train`/`val`) | **0 / 0** |
| InfoTree trajectory steps | **693** (`train=564`, `val=22`, `sealed_eval=107`, train-only alt proofs=374) |
| Verified negative tactic steps | **292** (`train=176`, `val=20`, `sealed_eval=96`) |

### Derived Theorem Kinds

| Kind | Count |
|---|---|
| `le_10000` | 44 |
| `nonneg` | 40 |
| `bool_range` | 29 |
| `bool_or` | 20 |
| `le_10000_pos` | 3 |
| `idemp` | 3 |
| `mono` | 3 |
| `nonneg_pos` | 3 |
| `pos_nonneg` | 1 |

### Proof Length Histogram (Steps)

| Steps | Theorems |
|---|---|
| 3 | 146 |

### Axiom Inventory (`#print axioms`)

| Axiom set | Theorems |
|---|---|
| `Quot.sound,propext` | 109 |
| `Classical.choice,Quot.sound,propext` | 33 |
| `none` | 4 |

## 6. Anti-Contamination & Toolchain Separation

- **`4.19.0` compatibility lane:** Kept strictly separate and immutable (`146` train + `58` val rows in `soak03-real-tlm`; `TheySingEvalProofs` `33` thms in `soak03_compat_419.json`). Excluded from all `SOAK-04` training datasets and primary `4.3x` metrics.
- **`mathcan_v435_eval_120` overlap fix:** Phase A audit caught **8 overlapping files** between `mathcan_v435_eval_120` (36 files, 112 theorems) and `soak03-real-tlm` (`BasinCodes.lean`, `CoarseStateDependence.lean`, `CollatzResonance.lean`, `DeferredObservability.lean`, `GLNAsymptoticPreorder.lean`, `GLNGatesAndSwaps.lean`, `GLNShtukasATGBridge.lean`, `Hodge.lean`). **All 36** `mathcan_v435_eval_120` files and **all 18** `soak03` fresh evaluation files are strictly excluded from `SOAK-04` training.
