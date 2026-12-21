# What has actually been rediscovered?

**Convolution has already emerged from dense weights under one-shot meta-learning.** [Zhou, Knowles & Finn, §5.1 and Fig. 4](https://arxiv.org/pdf/2007.02933#page=6) vary the teacher filter across tasks and reward adaptation from one example. The local `learn_sharing*.py` scripts jointly fit structure and coefficients on a classification split before freezing structure. Their failures leave the published result untested here. For attention, the strongest primitive searches I found supplied substantial architectural context. None demonstrated the whole sequence from affine maps through attention under one small budget.

Years use publication or first preprint. Scale gives reported search cost where verified, otherwise an example workload. Figures are author reports.

| Work | What the method recovered or left supplied | Compute or workload |
|---|---|---|
| [AutoML-Zero, Real et al., 2020](https://arxiv.org/pdf/2003.03384) | Evolved setup, prediction and update code from elementary math. Recovered a two-layer net with backprop, later gradient normalization and weight averaging. | Typically 100–1,000 CPU workers, up to 10k |
| [Evolving Reinforcement Learning Algorithms, 2021](https://arxiv.org/pdf/2101.03958) | AutoML-Zero follow-up evolved loss graphs. Rediscovered temporal difference learning from scratch. Improved variants started from DQN. | 300 CPUs × ~72 h, ~20k programs |
| [Meta-Learning Symmetries by Reparameterization, 2021](https://arxiv.org/pdf/2007.02933) | Meta-learned a linear map from task parameters to dense weights. Sharing patterns and test MSE support convolution recovery at rank one. | One-shot 1D regression, width 3, ranks 1/2/5 |
| [Towards Learning Convolutions from Scratch, Neyshabur, 2020](https://arxiv.org/pdf/2007.13657) | β-LASSO sparsified dense networks and recovered locality. Exact translation tying remains unestablished. | CIFAR-10/100, SVHN, default 400 epochs |
| [Augerino, 2020](https://arxiv.org/pdf/2010.11882) | Learned augmentation ranges within supplied transformation families, including full rotation on rotated MNIST. | 200 epochs in §§4,6 |
| [LieGAN, 2023](https://arxiv.org/pdf/2302.00236) | Adversarial distribution matching learned continuous generators including restricted Lorentz symmetry. | 100 epochs in example runs |
| [Learning Symmetries via Weight-Sharing with Doubly Stochastic Tensors, 2024](https://arxiv.org/pdf/2412.04594) | Soft permutations of a canonical kernel approximated shift-twist patterns on rotated MNIST. | 100–200 epoch experiments |
| [DreamCoder, 2021](https://arxiv.org/pdf/2006.08381) | Wake-sleep search compressed solutions into reusable functions. Learned sorting via nested abstractions. | 109 list tasks, learned-library sort search <10 min |
| [egg, 2021](https://arxiv.org/pdf/2004.03082) | Equality saturation shared equivalent expressions and verified TASO tensor identities under supplied axioms. | 0.52 s batched verification |
| [AutoBERT-Zero, 2021](https://arxiv.org/pdf/2107.07445) | Evolved variable-length arithmetic graphs with 2–4 projected inputs inside attention slots, plus convolution blocks. | 760+ candidates, ~24k V100 hours |
| [Primer, 2021](https://arxiv.org/pdf/2109.08668) | Mutated Transformer programs, finding squared ReLU and depthwise convolution after Q/K/V projections. | ~1.1 h average evaluation with early stopping |
| [Symbolic Discovery of Optimization Algorithms, 2023](https://arxiv.org/pdf/2302.06675) | AutoML-Zero-inspired evolution and simplification yielded Lion’s sign-based update. | ~3k TPUv2-days total |
| [AlphaEvolve, 2025](https://arxiv.org/pdf/2506.13131#page=17) | LLM code evolution sped up an existing FlashAttention kernel by 32% in one configuration. | GPU inference benchmark, search hours unverified |
| [ASI-Arch, 2025](https://arxiv.org/pdf/2507.18074) | Research agents proposed and tested linear attention variants within that family. | 1,773 experiments, ~20k GPU hours |
| [EvoTreeNAD, 2026](https://arxiv.org/pdf/2609.29016) | LLMs used ancestral validation results to design classifiers, beating listed MedMNIST baselines. | Up to 300 iterations, top three retrained |
| [Theta, Dec 2026](https://arxiv.org/abs/2612.25075) | Weight autoencoder embeds and reconstructs checkpoints at 2× compression. Prior identification remains untested here. | 50k models, 170B weight tokens per pretraining run |
| [Activation Oracles, 2025](https://arxiv.org/pdf/2512.15674) | Trained language models to explain activations, including identifying hidden target words. | Qwen3-8B training ~10 H100 hours |
| [Lean Formalization of Generalization Error Bound by Rademacher Complexity, 2025](https://arxiv.org/abs/2503.19605) | Lean 4/Mathlib formalizes uniform deviation bounds. Applying them to adaptive architecture selection needs further work. | Proof checking, no model search |

## Open in this evidence

- Can one fixed primitive language recover affine, MLP, convolution and attention within minutes on CPU?
- When does one-shot supervision identify the entire convolution subspace uniquely, up to basis changes?
- Can unpaired inputs elicit content-based retrieval without supplied attention slots or projected roles?
- Which exact algebraic equivalences preserve finite-step training under a specified initialization and optimizer?
- Can a discovered prior outperform known ones across untouched task families after accounting for adaptive selection and compute?

## Five tricks to steal

- **MSR** — Vary filters across episodes. Compare one-example adaptation MSE and learned sharing against a convolution oracle separately.
- **AutoML-Zero + egg** — Cache numerical fingerprints provisionally. Merge permanently only under justified rewrites.
- **DreamCoder** — Learn reusable functions by compressing solutions across tasks. Count library definitions in description length.
- **Primer + Lion** — Score quality at fixed time, promote cheaply, then retest simplified winners under fresh budgets.
- **Theta + Activation Oracles** — Treat weight clusters and activation explanations as hypotheses. Check them by intervening on inputs and measuring predicted behavior.

## Report to lead
- status: done
- confidence: high for the cited experiments, medium for novelty because coverage is selective.
- what remains / what I could not check: No replications, Lean builds or independent cost audits. Workload proxies cannot predict local runtime.
- where more effort would pay off: research, one replication worker for MSR §5.1. No extra agents for broad NAS cataloguing.
- surprises: The two local sharing failures coexist with published dense-to-convolution recovery under a different training objective.
