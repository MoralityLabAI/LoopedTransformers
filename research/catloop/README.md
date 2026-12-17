# CATLOOP: explicit reverse programs for shared-weight loops

CATLOOP provides a typed NumPy graph interpreter, a source transform that emits
an inspectable reverse program, and CPU experiments for checkpoint replay and
attention recomputation. The paired DataGoblin change replays verified rewrite
trajectories before admitting train examples through its existing curation lane.

The public upstream source now contains the reverse transform described in the
December 3 post. [SOURCES.md](SOURCES.md) records the inspected `pyncd` revision
and the policy choice it leaves to callers. This implementation independently
studies bounded loop scheduling, exact rewrite fixtures, and their connection to
evaluation-guided learning. Automating the mathematical reverse transform is
source-transformation automatic differentiation.

## Eight-stage status

| Stage | Delivered work | Execution status |
|---|---|---|
| CATLOOP-01 | Concrete shapes, float32/64 types, serialized graphs, shared inputs | CPU tests passed |
| CATLOOP-02 | Explicit reverse instructions and cotangent accumulation | PyTorch and finite-difference comparisons passed |
| CATLOOP-03 | Budget search over uniform segments and prefix replay; tiled attention | CPU memory accounting and gradient parity passed |
| CATLOOP-04 | Five bounded JSON task families; exact verifier; failed controls retained | 180 fixture attempts replayed |
| CATLOOP-05 | Typed lens laws, integer rewrites, shared-gradient algebra, deterministic replay | 20 Lean 4.34.1 certificates checked |
| CATLOOP-06 | Bounded Inkling proposal and repair capture with request receipts | Live capture blocked by absent configured route/credential |
| CATLOOP-07 | DataGoblin intake, existing curation integration, hill-climb recipes, distillation contract | 30 train roots admitted; CPU router fit executed; Baby Goblin checkpoint fit awaits its checkpoint and resource wrapper |
| CATLOOP-08 | Evaluation-guided transition and conditional goal-risk bound; matched curriculum pilot | Five paired student seeds executed; both arms reach the fixture ceiling |

The authoritative CPU artifacts are under [results/cpu_20261204](results/cpu_20261204).
[RESULTS.md](RESULTS.md) explains their quantities and scope. All source pins are
in [upstream.lock.json](upstream.lock.json).

## Core interface

```python
from research.catloop.examples import build_step, recurrent_feeds
from research.catloop.ir import compile_reverse, evaluate
import numpy as np

program = build_step(batch=2, width=4)
feeds = recurrent_feeds(2, 4, seed=7)
output = evaluate(program, feeds)
reverse = compile_reverse(program)
grads = reverse.run(feeds, np.ones_like(output))
print(reverse.to_dict())
```

The recurrent example computes

\[
h_{t+1}=\tanh((h_t\odot m_t)W+x+b).
\]

`W`, `b`, and `x` retain one identity across every visit. The compiler inserts
the additive cotangent updates required by repeated uses. Primitive rules cover
matrix multiplication, broadcasting, addition, multiplication, transpose,
reshape, reduction, scaling, tanh, ReLU, and stable softmax. Captured tapes copy
the required primal values. Forward-only execution releases dead intermediates.

`checkpoint.loop_vjp` executes this step under a budget for retained loop-state
snapshots. A visit-addressed random mask permits exact noise replay. The planner
enumerates every uniform interval and a prefix-replay fallback, then chooses the
feasible schedule requiring the fewest replayed forward calls. Its search domain
and byte model appear in every receipt.

The budget excludes the live forward/replay frontier, temporary primitive
arrays, model parameters, cotangents, gradient accumulators, and process overhead.
The benchmark separately records total runner RSS. Attention supports unmasked
single-head queries and keys of different lengths. Its tiled path saves row
maximum and row normalizer values and reconstructs each probability block during
the pullback.

## Reproduce on a Linux CPU host

Use Python 3.12 with one numerical worker thread. Dependencies for the
implementation are in `requirements.txt`; the independent oracle uses CPU
PyTorch 2.9.1.

```bash
python -m pip install -r research/catloop/requirements.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python -m pytest research/catloop/tests -q
python -m research.catloop.benchmark --out runs/catloop/benchmark
python -m research.catloop.gym --out runs/catloop/gym
python -m research.catloop.continual --out runs/catloop/pilot
python research/catloop/lean/verify_proofs.py \
  --lean /path/to/lean-4.34.1-linux/bin/lean \
  --output runs/catloop/lean.json
```

Each experiment requires a fresh output directory. The numerical benchmark caps
address space at 6 GiB and CPU time at 180 seconds. The student runs in a child
process capped at 2 GiB and 60 CPU seconds, with a 90-second parent timeout.
The checked-in workflow repeats the CPU experiments and verifies the Lean
release archive by SHA-256 before checking the proof package.

For the paired DataGoblin checkout:

```bash
# Inspect and retain the verifier digest, then use that exact value below.
sha256sum ../LoopedTransformers/research/catloop/gym.py
PYTHONPATH=src python -m datagoblin.catloop.ingest \
  --input ../LoopedTransformers/runs/catloop/gym/trajectories.jsonl \
  --catloop-root ../LoopedTransformers \
  --verifier-sha256 d743b2db130cb3acd97d921edcf415e4b2573330513860a47a458ef197482974 \
  --out runs/catloop/intake
```

DataGoblin's `research_loop` lane exposes `catloop_fixture`, `catloop_import`, and
`catloop_tiny_pilot`. Set `DATAGOBLIN_CATLOOP_ROOT` when the checkout lives outside
the usual sibling location. These recipes retain the existing lane's resource
checks and ledger. The curated candidates keep their origin and split, with
`training_ready=false` until a separate training gate accepts the candidate set.

## Inkling capture

The proposer accepts the documented free Inkling-2-Mini route through the
existing `TINKER_API_KEY` environment variable. A configured local server uses
`INKY_BASE_URL`, `INKY_MODEL`, and, when required, `INKY_API_KEY`. Its allowlist
accepts the specific free hosted model or a loopback Inkling endpoint.

```bash
python -m research.catloop.proposer --out runs/catloop/inkling --count 5
```

The default capture budget is ten requests, with at most one repair per task.
Authentication rejection stops capture immediately. Response bodies are bounded;
record hashes include the capture metadata. Every accepted proposal still passes
the environment verifier and the independent DataGoblin replay. Missing route
configuration writes a blocked receipt and returns exit code 2.

## Learning evidence

The public task partitions separate expression wrapper depths. The same five
core families occur across train, dev, and test, and the generator is fixed. The
tiny student learns a 50-parameter family router. A deterministic executor turns
that choice into a complete mathematical action. Its test scores describe this
router/executor system on those public fixtures.

The two curriculum arms receive equal update and example budgets. Development
loss drives acquisition for one arm, while the other cycles through the families.
Final test outcomes stay outside that selection procedure. Both arms reached
100% for every paired seed in the recorded run, so this pilot establishes a
working training path and exposes a ceiling for the acquisition comparison.

[MATHEMATICS.md](MATHEMATICS.md) derives a conditional bound for goal-risk change
from update alignment and update variance, then states retention and compute
constraints. The Lean proofs certify the exact algebra listed in their receipt.
The model-training results retain development-pilot status under the repository's
EvalMath mechanistic-power and FSI-01 evidence rules.
