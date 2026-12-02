# MPE-01 · Manifold pretraining for recurrent state

MPE-01 applies the centered linear CKA auxiliary objective to a small CPU-trained,
weight-tied transformer. The qualification compared four task domains at matched
token budgets and two learning rates over five paired seeds. The recurrent arithmetic
screen and the supplemental algebra-matched control both missed their paired criteria.
The accelerator gate remains closed. [Research report](../../reports/mpe01/README.md)

## Reproduce the runs

Run from the LoopedTransformers root with Python 3.12, CPU PyTorch and Matplotlib.
The published run used Windows and PyTorch 2.15.0+cpu. The Linux CI smoke uses the
CPU build of PyTorch 2.10.0. The commands create fresh output folders.

```bash
python -m research.mpe01 run tmp/mpe01-transformer
python -m research.mpe01 report tmp/mpe01-transformer
python -m research.mpe01 arithmetic-control tmp/mpe01-arithmetic
python -m research.mpe01 export tmp/mpe01-gdk
python -m pytest -q research/mpe01/test_mpe01.py
lean +leanprover/lean4:v4.34.1 research/mpe01/Quotient.lean
```

`run --smoke --adaptive` executes an eight-step, one-seed CI check and reads the
development partition. The full paired matrix uses a fixed window from 5% to 60%
of the update budget. `run --adaptive` can switch the prior off earlier when the
training-accuracy EMA reaches 50%. The gate rejects reactivation and always reserves
the final 40% or more for ordinary loss. Training runs on one CPU thread. Windows
enforces a Job Object commit cap over the process tree. Linux caps address space
with `RLIMIT_AS` and the harness starts no child processes. Both fail closed if the
limit cannot be applied. [Frozen protocol and endpoints](PROTOCOL.md)

With EvalMath installed or its `src` directory on `PYTHONPATH`, regenerate the
exploratory root-clustered correctness audit using the repository's FSI-01 bridge.

```bash
python -m research.mpe01.fsi reports/mpe01 tmp/mpe01-fsi-root-readout.json
```

## Geometries and controls

| Task | Observable concept geometry | Solver-derived loop targets |
| --- | --- | --- |
| Modular arithmetic | Circle characters of each operand in Z/13Z. Addition and subtraction act by rotation and inverse rotation. | Circle of the running partial residue |
| Boolean repair | Signed cube of violated local checks. Squared Euclidean distance is four times Hamming distance. | Cube of current repair bits under a low-to-high sweep |
| Pointer chasing | One-hot simplex over successor IDs at graph row tokens. Relabeling vertices acts by orthogonal permutation. | Current node under the reference walk |
| LBF boundary factors | Query-conditioned unary domain masks from incident factors. Hamming counts support changes due to one-edge projection. | Union of remaining domain masks at successive LBF-20M cutset layers before exact residual solving |

The loop and quotient arms average the concept-site and policy-site CKA losses
inside the same auxiliary coefficient. Both use only preterminal policy sites.
The shuffled arm permutes example rows independently by operation and token site
over the complete train bank. The random arm uses equal-dimensional Gaussian
coordinates with a stable code per concept and site. This preserves repeated concepts.
The harness drops constant target columns, standardizes the remaining columns and
computes linear CKA over centered rows. It uses feature cross-products for tall
matrices and Gram products for small batches. The task loss uses only terminal
class labels and model input contains only the public tokens. Policy targets live
in the loss and diagnostic path, outside the inference input.

For the fixed deterministic run-to-stop policy, the quotient class is the pair
`(steps remaining, terminal answer)`. Its transition decrements the step count
and leaves the answer invariant. Its only observable output is the terminal answer,
emitted at zero steps and retained in the absorbing state. Equality of all future
observations is equivalent to equality of the pair. One-hot coordinates encode
the two factors. This target contains the answer even before the policy emits it.
Lean certifies the abstract quotient law and the Python verifier separately checks
the concrete rollout of every fitted and evaluated task case. The quotient assumes
the fixed policy and does not cover alternative actions or perturbed state dynamics.

## DataGoblin and optional Aleph hook

`export` writes `sft.jsonl` in the GDK hill-climb SFT row format and a
`concept-annotations.jsonl` sidecar joined by row ID. Each row contains a
replayed symbolic trajectory in the assistant output and identifies the local
verifier. The sidecar contains sparse character spans in the user prompt, the
prompt hash and input-derived coordinates only. The manifest records payload
hashes, split-root hashes, and `training_ready: false`. The output includes 1,634
train rows and excludes held-out roots and extended pointer queries. The DataGoblin
curator admitted 1,498 rows with its default four-per-root cap. Joining the
sidecar to admitted IDs preserves that cap. [DataGoblin GDK](https://github.com/MoralityLabAI/DataGoblin/blob/master/gdk/README.md)

For an opt-in Aleph integration, call `bind_sites` with the fully rendered causal-LM
example, its user-prompt character offset and tokenizer offsets. This validates
the row and prompt hashes, checks span coverage and selects the last token of each
concept. Shift the bound positions by their packing offsets and pass selected
layer activations with the packed sites to `sparse_auxiliary`. The hook pools
rows by family and operation, skips insufficient or degenerate groups, and
returns a scalar for the existing LM loss schedule. Keep the planned prompt and
response masks. The hook has no job launcher or default trainer activation.
[Aleph protocol](https://github.com/MoralityLabAI/DataGoblin/blob/master/training/aleph_protocol.md)
