# Literature Scan — Looped Transformers & Tiny Recursive Models (2026-12-17)

Curated external papers relevant to the `LDT/TRM` hybrid (`a_t` + `h_t`) research gym, latent reasoning, and test-time depth scaling.

## Tiny Recursive Models (TRM) & Latent Recursion

| Paper | Venue / ID | Relevance to LoopedTransformers |
|---|---|---|
| **Less is More: Recursive Reasoning with Tiny Networks (TRM)** — Jolicoeur-Martineau | [arXiv:2510.04871](https://arxiv.org/abs/2510.04871) | Introduces the 7M-parameter 2-layer Tiny Recursive Model (`TRM`) achieving strong generalization on Sudoku, Maze, and ARC-AGI-1/2 via iterative hidden-state refinement. |
| **Latent Reasoning in TRMs is Secretly a Policy Improvement Operator** — Asadulaev | [arXiv:2511.16886](https://arxiv.org/abs/2511.16886) | Formalizes TRM latent recursion as a policy-improvement operator, identifying and eliminating "dead compute" steps across forward passes. |

## Looped Transformers & Test-Time Compute

| Paper | Venue / ID | Relevance to LoopedTransformers |
|---|---|---|
| **Reasoning with Latent Thoughts: On the Power of Looped Transformers** — Saunshi et al. | [arXiv:2502.17416](https://arxiv.org/abs/2502.17416) / [arXiv search](https://arxiv.org/search/?query=Reasoning+with+Latent+Thoughts+Looped+Transformers&searchtype=all) | Establishes theoretical expressivity of looped transformers for depth-heavy reasoning via implicit latent thoughts. |
| **Scaling Latent Reasoning via Looped Language Models (Ouro)** — Zhu et al. | [arXiv:2510.25741](https://arxiv.org/abs/2510.25741) | Pre-trained LoopLM family up to 7.7T tokens with entropy-regularized adaptive depth. |
| **Scaling up Test-Time Compute with Latent Reasoning (Recurrent-Depth)** — Geiping et al. | [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) | Demonstrates recurrent-depth scaling in 3.5B models matching larger footprints via internal block iteration. |
| **Cyclic Fixed Points and Stages of Inference in Looped Reasoning Models** — Blayney et al. | [arXiv:2604.11791](https://arxiv.org/abs/2604.11791) | NeurIPS 2026 study showing recurrent layers converge to distinct fixed points and stable attention-head stages across loop iterations. |
