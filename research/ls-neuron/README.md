# LS-NEURON (01–17): compact recurrent circuits

Preservation-only research archive. The original source, tiny circuit coefficients, protocols, figures and tracked development receipts are kept byte-for-byte under [snapshot/](snapshot/). No workflows, shared modules, or release paths are changed. Use the linked source branches for reproduction where a command assumes the original repository root. No new experiments or certificates are claimed.

The exact certificates apply to the registered recurrence and perturbation bounds. Training and search outcomes use separate evidence gates. [LS14](snapshot/mechinterp/ls_neuron14/README.md) failed its locked repair gate. [LS17](snapshot/mechinterp/ls_neuron17/README.md) reports 11/24 repairs for each allocation, with different repaired seeds, on an already exposed development cohort. The post-hoc union uses both arms and twice the opportunity budget; it is not either arm’s score.

| Study | Source PR | Source commit |
|---|---|---|
| [LS-NEURON-01](snapshot/mechinterp/ls_neuron01/README.md) | [#357](https://github.com/MoralityLabAI/LoopedTransformers/pull/357) | [4615eb14](https://github.com/MoralityLabAI/LoopedTransformers/commit/4615eb14396a61dca590eb88b71e8718110ddc13) |
| [LS-NEURON-02](snapshot/mechinterp/ls_neuron02/README.md) | [#359](https://github.com/MoralityLabAI/LoopedTransformers/pull/359) | [080bbf16](https://github.com/MoralityLabAI/LoopedTransformers/commit/080bbf163367b2d6fd5dd8cd387b5fa06018c55c) |
| [LS-NEURON-03](snapshot/mechinterp/ls_neuron03/README.md) | [#364](https://github.com/MoralityLabAI/LoopedTransformers/pull/364) | [9aca7fe9](https://github.com/MoralityLabAI/LoopedTransformers/commit/9aca7fe990c5b7a039b8ae75710eb8090962df13) |
| [LS-NEURON-04](snapshot/mechinterp/ls_neuron04/README.md) | [#369](https://github.com/MoralityLabAI/LoopedTransformers/pull/369) | [2c09c7a2](https://github.com/MoralityLabAI/LoopedTransformers/commit/2c09c7a28ba7a41a7b44ff9c6230d7fafefa2245) |
| [LS-NEURON-05](snapshot/mechinterp/ls_neuron05/README.md) | [#371](https://github.com/MoralityLabAI/LoopedTransformers/pull/371) | [96098833](https://github.com/MoralityLabAI/LoopedTransformers/commit/96098833ef210a9d5fc4be145f2a0f5dc08519b6) |
| [LS-NEURON-06](snapshot/mechinterp/ls_neuron06/README.md) | [#373](https://github.com/MoralityLabAI/LoopedTransformers/pull/373) | [be3f8299](https://github.com/MoralityLabAI/LoopedTransformers/commit/be3f8299696d761250c529b851d2abdf6159daf7) |
| [LS-NEURON-07](snapshot/mechinterp/ls_neuron07/README.md) | [#375](https://github.com/MoralityLabAI/LoopedTransformers/pull/375) | [91a9d303](https://github.com/MoralityLabAI/LoopedTransformers/commit/91a9d303f34b7f9d40e30844a6d5f43a6f87450b) |
| [LS-NEURON-08](snapshot/mechinterp/ls_neuron08/README.md) | [#377](https://github.com/MoralityLabAI/LoopedTransformers/pull/377) | [e1a40569](https://github.com/MoralityLabAI/LoopedTransformers/commit/e1a40569548bb00599696cbeb39043ab29164a8c) |
| [LS-NEURON-09](snapshot/mechinterp/ls_neuron09/README.md) | [#379](https://github.com/MoralityLabAI/LoopedTransformers/pull/379) | [429fd716](https://github.com/MoralityLabAI/LoopedTransformers/commit/429fd71614c82033fb275359fd89a2aafccb93d9) |
| [LS-NEURON-10](snapshot/mechinterp/ls_neuron10/README.md) | [#381](https://github.com/MoralityLabAI/LoopedTransformers/pull/381) | [1836d3c6](https://github.com/MoralityLabAI/LoopedTransformers/commit/1836d3c600eacb816ad0251bdeb13e8dbd3b5b9d) |
| [LS-NEURON-11](snapshot/mechinterp/ls_neuron11/README.md) | [#382](https://github.com/MoralityLabAI/LoopedTransformers/pull/382) | [07efe59a](https://github.com/MoralityLabAI/LoopedTransformers/commit/07efe59a590c30bdfeff93f2f609d7064568c027) |
| [LS-NEURON-12](snapshot/mechinterp/ls_neuron12/README.md) | [#384](https://github.com/MoralityLabAI/LoopedTransformers/pull/384) | [75aeb9ae](https://github.com/MoralityLabAI/LoopedTransformers/commit/75aeb9ae914636a4d70b576e331fbfb72c0daf7d) |
| [LS-NEURON-13](snapshot/mechinterp/ls_neuron13/README.md) | [#385](https://github.com/MoralityLabAI/LoopedTransformers/pull/385) | [88aef2c1](https://github.com/MoralityLabAI/LoopedTransformers/commit/88aef2c14c6b9d75775c2379c2ee5cc6ce5484a9) |
| [LS-NEURON-14](snapshot/mechinterp/ls_neuron14/README.md) | [#387](https://github.com/MoralityLabAI/LoopedTransformers/pull/387) | [ba4c7dd5](https://github.com/MoralityLabAI/LoopedTransformers/commit/ba4c7dd52a98e36d4997c7945803d5bc706b2eef) |
| [LS-NEURON-15](snapshot/mechinterp/ls_neuron15/README.md) | [#388](https://github.com/MoralityLabAI/LoopedTransformers/pull/388) | [c198af6b](https://github.com/MoralityLabAI/LoopedTransformers/commit/c198af6b3302849e91eec5d5462a626559fbc780) |
| [LS-NEURON-16](snapshot/mechinterp/ls_neuron16/README.md) | [#389](https://github.com/MoralityLabAI/LoopedTransformers/pull/389) | [57b19f8d](https://github.com/MoralityLabAI/LoopedTransformers/commit/57b19f8d38a624f6a47b91386e95663d324d0878) |
| [LS-NEURON-17](snapshot/mechinterp/ls_neuron17/README.md) | [#390](https://github.com/MoralityLabAI/LoopedTransformers/pull/390) | [389442cb](https://github.com/MoralityLabAI/LoopedTransformers/commit/389442cbb9436811c6fb659b313d43755e7f4ddd) |

[Source blob manifest](SOURCE_BLOBS.tsv) covers all 295 original tracked paths. LS01 is an adjacent independent draft; LS02–17 are one stack.
