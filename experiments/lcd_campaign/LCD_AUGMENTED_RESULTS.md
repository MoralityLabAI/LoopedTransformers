# LCD-10 and LCD-08B: augmented diagnostics, native paired runner, vector calculus

## CPU synthetic execution

Run:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lcd_campaign/augmented_gym.py --out /tmp/lcd_augmented
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/lcd_campaign/paired_native.py --mock

Seeds 132..151, six generated families, 64 independent cases per seed/family, 7680 cases. Two 12-dimensional blocks, three observed exits. Both coefficient estimators use the same frozen signed rule and modify only terminal coordinates. All seven arms paired. First-pass shift changes the initial observed state; subsequent two observed transitions are stationary. Full-state estimator concatenates two blocks with equal coordinate weights; real Inkling across all token positions is not modeled. No training or GPU.

| Arm | Mean terminal error ratio | Exact terminal sign state | Bit accuracy | Norm harm |
|---|---:|---:|---:|---:|
| Base | 1 | .314323 | .895866 | 0 |
| Fixed | 1.191867 | .232682 | .868218 | .870052 |
| Terminal signed | .637768 | .561589 | .938270 | .006250 |
| Augmented signed | .852286 | .404818 | .911285 | .003385 |
| Augmented RMS | .885659 | .404818 | .911285 | .005990 |
| Terminal sham | 1.162367 | .257292 | .873557 | .569661 |
| Augmented sham | 1.063273 | .291146 | .888368 | .243490 |

Terminal gate .663542, augmented gate .292578, disagreement .392057. Hidden-dominant family: error .081 terminal vs .999 augmented, augmented gate .000781. Terminal exact vs base 1992 wins, 93 losses, difference .247266, descriptive 20-seed-block bootstrap interval [.239193,.255599]. Terminal vs matched-dose sham 2430 wins, 93 losses, difference .304297 [.295833,.312630]. Terminal vs augmented 1286 wins, 82 losses, difference .156771 [.150521,.163021]. Bootstrap seeded 123 with 20000 draws across seeds, aggregating families within seed. Harm means >1% increase in terminal norm error. Sham direction is matched in float64 L2 dose; no claim about native dose. These are fixed-generator synthetic diagnostics, no external preregistration or native FSI-01 confirmation. Guard, families and dimension selected by author.

Executed source Git blobs: augmented_gym.py 510822dfbc5f8386c419e5b15e0c8b1c4687b45b; paired_native.py cf28ecbd1e892552b792b345963b784146bbbf84. Raw gzip SHA256 cc303a6b066d17c364e631b698f488f95e6320a4dfa08934e12946d48b012d8f. Summary SHA256 6a091ba7c8bc8d42c5bf84b95b8f3d616c1c78799aa5e6a1365a4b2a13b7d370. Receipts available in local evidence archive, regenerate with command above; gzip timestamps and timings vary.

## Native paired runner

Pinned Transformers file source blob, version and checkpoint weights checked. CPU batch one, 1..64 provided development roots, at most 256 prompt tokens, at most four threads. No cache, no downloads. Manifest maps root IDs to objects with prompt and target string; target must append exactly one tokenizer token without changing prompt IDs. Example invocation:
    PYTHONPATH=. python experiments/lcd_campaign/paired_native.py --snapshot /path/to/pinned/snapshot --manifest roots.json --out /tmp/lcd_native_paired --max-tokens 128 --threads 2

Eight paired arms: clean, zero, fixed, terminal signed, terminal sham, augmented signed, augmented sham, augmented RMS. Hooks capture layer 11 and 17, verify final layer-11 output matches last suffix-bank slot, verify corrected layer-17 output reaches layer 18 and appended bank reaches layer 19, preserve raw writers, original bank and prefix. Compare unhooked, clean and zero logits exactly. Record logits, target logprob, KL, top1, realized edit dose and timing; stop on realized sham mismatch (>10% relative tolerance with tiny absolute floor). Eight-arm mock test and Python syntax checks passed; neither establishes native parity. Native run unavailable in this environment, no actual checkpoint inference or full-task generation, no measured memory ceiling. Before invoking loader verify physical RAM headroom and avoid concurrent jobs. Full recurrent state includes tokenwise bank/hidden arrays; last-token concatenation is a diagnostic projection. Do not deploy on the basis of this pilot.

## Lean extension

VectorResidual.lean adds seven candidate theorems, including module-valued nonlinear/affine identities, two-phase composition, two-sided norm residual bound, certified residual margin, step perturbation and weighted readout perturbation. Original scalar 5/5 replay already passed (46341432914). Initial vector run 46350117772 failed strict lint and abs-value syntax; six extensions printed standard axioms without sorryAx, last did not. Corrected source at 9095fd40108e27c50e0635287edff04465729921; fresh strict replay required before calling all seven verified. No weakening of conclusions; removed unnecessary NormedSpace assumptions for norm-only theorems. All bounds assume their stated inequalities, not properties established for Inkling.
