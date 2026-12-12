# Memory Is All You Need — Recursive Predictive-State Memory

This research branch implements **Recursive Predictive-State Memory (RPSM)** as the default memory backend for a memory-augmented Transformer. The previous **MOSAIC** and **Predictive Posterior Memory (PPM)** implementations remain available as comparison baselines.

The central research question is not simply how to store more tokens. It is:

> How can a bounded recurrent state preserve the information from the observed history that is needed to predict relevant future continuations, while remaining correctly updateable when new events arrive?

RPSM is an experimental, learned approximation to a recursively updated predictive state. It is not claimed to be an exact or universally optimal finite-memory solution for arbitrary data streams.

## What is included

- **RPSM backend** (`model/rpsm.py`): recurrent predictive core, bounded adaptive key/value basis, bounded residual ring, uncertainty/confidence signal, and forkable state.
- **Predictive-closure training** (`model/memnet.py`): a causal full-context teacher is distilled into the memory-conditioned online student.
- **Counterexample-guided refinement**: teacher/student disagreement can create a bounded correction entry in the predictive basis.
- **Finite candidate search**: `MemNet.find_counterexample()` exhaustively evaluates a supplied finite set of candidate next tokens and returns the highest-disagreement candidate.
- **Paired counterfactual training** (`data/counterfactual_branching.py`): one shared support prefix is encoded once, the state is forked, and two mutually exclusive updates are learned against identical queries.
- **Streaming support**: pass the returned state to the next `MemNet.forward()` call to continue a sequence without replaying the prefix.
- **MOSAIC and PPM baselines**: select with `--architecture mosaic` or `--architecture predictive_bayes`.
- **Tests and mechanism benchmark**: streaming equivalence, branch isolation, gradients, bounded state, posterior checks, and baseline smoke coverage.

## Architecture overview

```text
                  observed token / event
                           |
                           v
                 Transformer controller
                           |
              +------------+-------------+
              |                          |
              v                          v
       read address                 write address/value
              |                          |
              v                          v
       RPSM retrieval <--------- RPSM state update
              |                 - recurrent predictive core
              |                 - adaptive key/value basis
              |                 - surprise residual ring
              v                          |
       memory-conditioned prediction    |
              |                          |
              +------------+-------------+
                           |
                 task prediction loss
                           |
        causal full-context teacher (training only)
                           |
                predictive-closure KL
                           |
           counterexample-guided refinement
```

### RPSM state

For each batch element the state contains:

- `core`: recurrent predictive state;
- `basis_keys`, `basis_values`, `basis_active`: bounded associative basis;
- `basis_age`, `basis_usage`: simple retrieval/eviction statistics;
- `residual_keys`, `residual_values`, `residual_active`: bounded ring for high-surprise innovations and evicted traces;
- `last_read`, `last_confidence`: feedback to the controller;
- `pending_key`, `pending_key_valid`: bind a key token to a following value token;
- `steps`, `counterexamples`: stream position and refinement count.

The basis and residual channel are bounded by configuration. When the basis is full, an eviction policy chooses a weakly supported entry; its aggregate trace can be passed to the residual ring. This is a practical bounded approximation, not lossless compression.

## Mathematical formulation

Let `h` be an observed history and `e` a finite future experiment/continuation. Define its predictive map

$$
\Psi_h(e)=P(e\mid h).
$$

Two histories are predictively equivalent if

$$
h_1\sim h_2 \iff \Psi_{h_1}(e)=\Psi_{h_2}(e)\quad\forall e.
$$

Any exact memory must distinguish histories from different equivalence classes. Otherwise identical memory states would have to produce identical predictions for all future experiments, contradicting exactness.

If a new observation `x` arrives, an exact predictive state satisfies

$$
P(e\mid h,x)=\frac{P(xe\mid h)}{P(x\mid h)},
$$

whenever `P(x|h)>0` and the predictive state contains the required continuation probabilities. This gives an exact recursive update for a fully represented predictive state. RPSM learns an approximation to this object with a neural recurrent core and bounded associative corrections; its current implementation does not explicitly store every continuation probability.

For finite-alphabet weighted sequence models, predictive Hankel matrices connect finite linear state dimension to matrix rank. This is a useful exact theory for restricted process classes, not a proof that natural-language histories have a small finite rank.

### Why no universal finite memory exists

Suppose there are `N` arbitrary keys and each can be assigned one of `K` values. There are `K^N` possible key/value tables. If any key may be queried later and all answers must be exact, the memory must distinguish all tables, requiring at least

$$
\log_2(K^N)=N\log_2 K
$$

bits. Thus an exact fixed-size memory cannot represent arbitrary growing associative tables without assumptions about the data, query distribution, or tolerated error.

### Approximate sequence guarantee

If the expected conditional KL error at step `t`, measured under the data-generating history distribution, is at most `epsilon_t`, the chain rule gives a bound on expected joint-sequence KL by `sum_t epsilon_t`. Pinsker's inequality then yields a total-variation bound of `sqrt(sum_t epsilon_t / 2)`. This is a bound on a specified distribution and horizon; it is not automatically a guarantee for unseen adversarial queries.

The formal arguments, assumptions, and limitations are in [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md).

## Installation

Python 3.10+ is recommended. Install the project dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## Verify the project

```bash
python -m pytest -q
python -m compileall -q .
```

The release was validated with **58 passing tests** in the authoring environment. See [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) for the exact validation scope and the small smoke-run outputs. A passing test suite establishes implementation invariants, not superiority over other memory architectures.

## Train RPSM

The default task is paired counterfactual branching: a shared support prefix is forked into two futures, each changing the same key to a different value. Both futures are queried with the same keys.

```bash
python train.py \
  --task counterfactual \
  --architecture rpsm \
  --epochs 20 \
  --batch-size 16 \
  --num-pairs 5 \
  --num-queries 5 \
  --delay-len 100 \
  --closure-weight 0.10 \
  --basis-rate-weight 0.005 \
  --basis-slots 64 \
  --residual-slots 8 \
  --counterexample-threshold 0.20 \
  --seed 42 \
  --output checkpoints/rpsm_counterfactual.pt
```

For a fast integration smoke test:

```bash
python train.py \
  --task counterfactual \
  --epochs 1 \
  --batch-size 2 \
  --num-pairs 3 \
  --num-queries 2 \
  --delay-len 3 \
  --steps-per-epoch 2 \
  --no-save
```

The full-context teacher uses a causal attention mask and is stop-gradient. It sees the prefix plus the current branch, but not future tokens beyond the prediction position. Closure distillation is a training surrogate: the teacher is the same Transformer controller with full causal context and zero external-memory read, not an oracle for the true data distribution.

## Train comparison baselines

MOSAIC:

```bash
python train.py --task associative --architecture mosaic --epochs 20 --seed 42
```

Predictive Posterior Memory:

```bash
python train.py --task associative --architecture predictive_bayes --epochs 20 --seed 42
```

RPSM on the single-branch update task:

```bash
python train.py --task branching --architecture rpsm --epochs 20 --seed 42
```

The PPM posterior is exact only within its specified learned-feature linear-Gaussian key/value model with a fixed feature map during each posterior episode. It is not assumed to be universally optimal.

## Counterexample search and refinement

The public API accepts a memory state and the full history that produced it:

```python
import torch
from config import BaseConfig
from model.memnet import MemNet

cfg = BaseConfig()
model = MemNet(cfg).eval()

history = torch.tensor([[1, 5, 2, 6, 3, 7]])
write_mask = torch.tensor([[False, True, False, True, False, True]])
write_key_mask = torch.tensor([[True, False, True, False, True, False]])

with torch.no_grad():
    _, _, _, state = model(
        history,
        write_mask=write_mask,
        write_key_mask=write_key_mask,
        return_state=True,
    )
    counterexample = model.find_counterexample(history, state)
    refined_state, diagnostics = model.refine_with_counterexample(
        state, counterexample
    )

print(counterexample["token"], counterexample["kl"])
print(diagnostics["expanded"])
```

If `candidates` is omitted, the search enumerates the model vocabulary. If supplied, it searches only those token IDs. This is exhaustive over that finite set, not over all possible natural-language queries. Refinement is bounded by the configured basis capacity and can evict an older entry.

## Continue a stream

```python
with torch.no_grad():
    logits_1, _, _, state = model(chunk_1, return_state=True)
    logits_2, _, _, state = model(chunk_2, memory_state=state, return_state=True)
```

To train closure on a later chunk, provide the exact prefix to the teacher:

```python
logits, _, aux, state = model(
    chunk_2,
    memory_state=state,
    teacher_prefix=chunk_1,
    compute_closure=True,
    closure_mask=target_mask,
    return_attn=True,
    return_state=True,
)
```

The prefix is used only by the teacher. The student continues from `memory_state`.

## Mechanism benchmark

```bash
python benchmarks/run_rpsm_benchmark.py --seed 31415 --basis-slots 32 --residual-slots 4
```

The benchmark checks:

- full-sequence versus chunked-stream recurrence equivalence;
- finite-vocabulary candidate disagreement against a causal full-context teacher;
- bounded counterexample-driven basis expansion;
- active basis/residual capacity.

It is intentionally labelled as a **mechanism benchmark, not a task leaderboard**. Results are documented in [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md).

## Important limitations

1. RPSM does not compute an exact minimal causal state or the exact predictive Hankel rank. It learns a finite recurrent approximation.
2. The closure loss distils a same-model causal full-context teacher. Teacher errors and the teacher/student architecture gap can affect the learned state.
3. The adversarial query search is finite-vocabulary and only exhaustive over its candidate set.
4. Counterexample correction is a learned projection of teacher/student predictive disagreement. It is a bounded refinement heuristic, not a theorem that all future distinctions will be recovered.
5. The rate penalty is active-slot occupancy, not a direct estimate of mutual information or description length.
6. No claim is made that RPSM currently outperforms MOSAIC, PPM, Titans, ATLAS, or other published systems. Such a claim requires matched-compute, multi-seed experiments on external memory benchmarks.
7. Default positional embeddings impose a maximum sequence length. Streaming beyond it needs a relative/rotary positional scheme or an explicit position policy.

## Project layout

```text
model/
  controller.py                 Transformer controller
  memnet.py                     Backend selection, closure, branching, search
  rpsm.py                       Recursive predictive-state memory
  predictive_memory.py          PPM comparison baseline
  associative_memory.py        MOSAIC comparison baseline
  memory_bank.py                MOSAIC storage primitives
data/
  counterfactual_branching.py   Paired, shared-prefix counterfactual task
  branching_predictive.py       Single-branch update task
  associative_recall.py         Associative recall
  copy_dataset.py               Copy task
  omniglot_dataset.py           Omniglot-style task
tests/                          Unit and integration tests
benchmarks/                     Reproducible mechanism and baseline probes
```

## Quick-start notebook

Open [`notebooks/rpsm_quickstart.ipynb`](notebooks/rpsm_quickstart.ipynb) to run a small paired-branch example and finite-vocabulary counterexample search interactively.

## Research documentation

- [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md): derivations, assumptions, and falsifiable hypotheses.
- [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md): exact commands, outputs, and scope of validation.
- [`CHANGELOG.md`](CHANGELOG.md): implementation history.

## License

See [`LICENSE`](LICENSE).
