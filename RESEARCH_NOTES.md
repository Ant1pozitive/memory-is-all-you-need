# Research notes: toward utility- and interference-aware memory

## What this patch does

This patch is deliberately conservative. It fixes two correctness issues and makes one retrieval-policy change:

1. The learnable decay gate is initialized with `logit(configured_decay)`. Previously the parameter was initialized to `0.99` and then passed through sigmoid, yielding approximately `0.729` rather than the configured `0.99`.
2. The random expert in the meta retrieval policy is replaced by a deterministic age-prior expert. The controller now chooses among content-based retrieval, uniform retrieval, and an age-based distribution. The age tensor for STM/LTM is passed explicitly.
3. Tests were rewritten to match the current API and now exercise reset, read/write, deterministic inference, decay initialization, synthesis, and a complete forward/backward pass.

This is not evidence of a new state-of-the-art memory architecture. It is a correctness and reproducibility patch that makes subsequent experiments more interpretable.

## Research context and novelty boundary

The project already combines dual-store memory, graph association, learned addressing, consolidation, and synthesis. These are useful ingredients, but none alone establishes novelty.

A particularly important recent comparison is **Titans: Learning to Memorize at Test Time** (NeurIPS 2025). Titans uses a learned neural long-term memory, surprise-driven updates, momentum, and adaptive forgetting. Therefore, simply adding surprise-gated writing or another decay gate would not be a defensible novelty claim. See:

- https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html
- https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/

ATLAS also studies higher-capacity test-time memorization and more expressive memory management:
https://arxiv.org/abs/2505.23735

## Candidate research direction: counterfactual utility and interference-aware consolidation

### Hypothesis 1 — Utility is not the same as access frequency

A memory can be frequently retrieved but not useful. Track the *marginal effect* of a retrieved slot on prediction quality:

`utility_i ~= loss_without_i - loss_with_i`

The exact counterfactual can be approximated with leave-one-slot-out retrieval, a small learned critic, or randomized slot masking. This separates popularity from causal contribution to task performance.

**Prediction:** utility-weighted consolidation should outperform access-count consolidation on associative recall with distractors and on continual task streams.

### Hypothesis 2 — Interference should be measured before consolidation

Two memories can be individually useful but destructive when retrieved together. Estimate pairwise interference by measuring the change in task loss when both are activated versus each activated separately:

`interference(i,j) = loss(i,j) - loss(i) - loss(j) + loss(empty)`

Use this signal to avoid consolidating highly interfering traces into the same representational neighborhood. The memory graph could encode both positive association and negative interference rather than only nonnegative Hebbian co-activation.

**Prediction:** explicit interference-aware placement should reduce catastrophic forgetting as the number of learned associations grows.

### Hypothesis 3 — Consolidation should be reversible

Instead of destructively moving STM slots into LTM, store a compact provenance record: source slot, destination slot, timestamp/step, and a low-cost reconstruction residual. If a consolidated trace later causes interference, the system can split or roll back the merge.

**Prediction:** reversible consolidation improves retention under non-stationary streams without requiring a larger memory budget.

### Proposed decisive experiments

Use fixed seeds and at least 5 independent runs. Report mean and standard deviation, not a single best run.

| Experiment | Baselines | Primary metrics |
|---|---|---|
| Copy with extrapolated delay | Transformer, current MemNet | exact sequence accuracy vs delay |
| Associative recall with distractors | content-only, graph-only, current MemNet | query accuracy, retrieval precision |
| Continual association stream | no consolidation, current consolidation, utility consolidation | average accuracy, forgetting |
| Correlated-memory stress test | random placement, similarity placement, interference-aware placement | interference, recall, capacity |
| Ablation | remove graph, age expert, synthesis, STM/LTM | accuracy, memory writes, latency |

### Controls that matter

- Equal parameter count and equal number of memory slots.
- Equal optimizer, token budget, batch size, and training steps.
- Separate validation and test seeds.
- Report memory writes, slot occupancy, retrieval entropy, and wall-clock latency.
- Compare against a plain Transformer and a content-addressed external-memory baseline.
- Include a no-op/random-memory control to verify that gains come from learned memory rather than extra parameters or compute.

Do not claim novelty until a literature search and controlled ablations support it. The strongest paper would make one narrow claim, derive a measurable prediction, and falsify it against strong baselines.

## Test status

The included unit/integration suite is run with:

```bash
PYTHONPATH=. python -m pytest -q
```

The smoke test checks forward and backward execution on CPU. It does **not** establish task-level accuracy, scaling behavior, or superiority over Transformers. Those require the benchmark experiments above.
