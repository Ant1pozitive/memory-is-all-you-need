# Memory Is All You Need

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-informational.svg)](tests/)

> **MOSAIC-MemNet — Multi-timescale, Online, Sparse Associative and Interference-Calibrated Memory**

This repository is an experimental research implementation of a Transformer controller backed by an explicit, online key/value memory. The current default architecture is **MOSAIC**. It replaces the first prototype's single-vector memory slots with separate address and payload representations, precision-aware writes, conflict handling and utility-guided consolidation.

The goal is to investigate a specific hypothesis:

> A finite neural memory can retain more *useful and distinguishable* information when it tracks uncertainty and address/payload conflicts, rather than treating every slot as an equally reliable vector.

This is a research hypothesis, not a claim that the implementation is novel, state of the art, or already superior to published systems. The current benchmarks are synthetic mechanism tests; broad language-model evaluation remains future work.

---

## 1. Architecture

```mermaid
flowchart TD
    X[Input token] --> C[Transformer controller]
    R[Previous read state] --> C
    C --> Q[Query key]
    C --> WK[Write address]
    C --> WV[Write payload]
    Q --> S[Fast episodic STM]
    Q --> L[Slow consolidated LTM]
    S --> F[Confidence-weighted fusion]
    L --> F
    F --> Y[Current-token prediction]
    F --> R2[Next controller state]
    WK --> W[Precision-aware writer]
    WV --> W
    W --> S
    S --> CF[Leave-one-slot-out influence]
    CF --> U[Memory utility estimate]
    U --> K[Utility-guided consolidation]
    K --> L
```

### 1.1 Content-anchored, context-refined addressing

The controller creates one shared read/write address:

\[
k_t = W_c e(x_t) + \sigma(g) W_h h_t, \qquad g_{init}=-2.
\]

The content term keeps lookup stable when the same token is encountered after a different history; the smaller learned context residual can separate context-dependent meanings. Read and write use the same address projection, reducing address drift between storage and retrieval. This is a design hypothesis, not a guarantee that contexts are always separable.

### 1.2 Explicit address/payload separation

Each slot stores distinct vectors:

- `keys`: what should activate this record;
- `values`: what should be returned after activation.

This makes associative storage explicit. The first prototype stored both roles in one slot vector, which made it difficult to reason about key collisions and payload updates independently.

### 1.3 Precision-aware online writes

Each slot stores per-dimension key and value precision. A compatible new observation is blended using a Kalman-style gain:

\[
\kappa = \frac{P_{obs}}{P_{old}+P_{obs}},\qquad
\mu' = \mu + \kappa(x-\mu),\qquad
P' = P_{old}+P_{obs}.
\]

The writer merges an observation only when both its address and payload are sufficiently compatible. If the address is similar but the payload is inconsistent, MOSAIC allocates a separate trace and increases ambiguity metadata for the colliding records. When the bank is full, an eviction score balances accumulated read influence, precision and age.

This is inspired by the stability/plasticity and uncertainty themes in Bayesian memory and test-time learning research; it is not presented as a new Bayesian filtering algorithm.

### 1.4 Sparse retrieval with explicit uncertainty

For each memory head, retrieval ranks occupied slots using a score of the form:

\[
s_i(q)=\beta\,\cos(q,k_i)
 + \eta\log P_i
 - \lambda_a A_i,
\]

where `P_i` summarizes key/value precision and `A_i` is an ambiguity estimate. Only the top-k candidates participate in the read.

Confidence combines five signals: (1) concentration within the selected top-k, (2) the margin between the best and second-best retrieval scores across the *entire active bank*, (3) positive address evidence, (4) precision of the selected records, and (5) an exponential ambiguity penalty. Precision is query-local: unrelated low-precision slots do not reduce confidence in a well-supported match.

STM and LTM reads are fused in proportion to their confidence, and the bounded aggregate confidence is exposed as a separate scalar feature. It is passed both to the current prediction head and into the next recurrent controller step. This matters because a LayerNorm'd read vector alone does not reliably communicate how uncertain its source was. An empty bank returns a zero vector and zero confidence rather than an invalid softmax.

### 1.5 Counterfactual influence for consolidation

A simple access count rewards frequently activated slots, including redundant ones. MOSAIC instead estimates a leave-one-slot-out effect. For each retrieved slot, it compares the full read with the read that would remain if that slot were removed and the remaining attention weights renormalized:

\[
I_i = w_i\,\|r-r_{-i}\|\,\max(0,\cos(q,k_i)).
\]

The exponentially averaged influence estimate is used as the slot's utility signal. STM records with sufficient utility are copied/merged into LTM using the same precision-aware writer. This is a representation-level counterfactual influence estimate, **not** a true downstream task-loss counterfactual or causal attribution score.

### 1.6 Pair-bound writes

Some tasks provide a key and its value in consecutive positions. The model supports a `write_key_mask`: the key representation is buffered, then bound to the payload emitted at the next `write_mask` position. Single-token payload tasks can use `write_mask` alone.

### 1.7 Streaming state

`MemNet.forward(..., return_state=True)` returns a `MOSAICState`, including the previous read vector, its confidence, the pending pair key and both memory banks. Pass that state to the next call to continue the same stream. Call `state.detach()` between chunks when truncated backpropagation through time is desired. For chunks longer than `max_seq_len`, the learned positional embedding table is reused cyclically; the memory state itself is not reset.

---

## 2. What changed from the first prototype

| Area | Previous prototype | Current default |
|---|---|---|
| Slot representation | One vector per slot | Separate address key and payload value |
| Address design | Shared content/context feature | Stable content anchor + learnable contextual residual; same projection for read/write |
| Write update | Erase/add over top-k slots | Precision-weighted update with merge/split decision |
| Conflicting records | Similarity-only merge | Split similar-address / incompatible-payload records and mark ambiguity |
| Retrieval confidence | Learned scalar head | Evidence × concentration × precision × ambiguity calibration |
| Consolidation | Usage/entropy heuristic | EMA of leave-one-slot-out representation influence |
| Sequence state | Mutable state kept on the module | Explicit per-stream `MOSAICState` |
| Pair recall | No explicit key/value pairing contract | `write_key_mask` + `write_mask` binding |
| Positional encoding | First position reused at every token | Correct per-step positional index |
| Training data | Stale dataset interfaces and labels | Deterministic finite datasets with explicit memory write masks |
| Training/evaluation | Incompatible train/test APIs | Unified `run_epoch`, ignored-label loss and smoke-test options |

The original `model/memory_bank.py` is retained as a historical baseline/reference, but the default `MemNet` now uses `model/associative_memory.py`.

---

## 3. Installation

Python 3.10+ and PyTorch 2.4+ are recommended.

```bash
git clone https://github.com/Ant1pozitive/memory-is-all-you-need.git
cd memory-is-all-you-need
pip install -r requirements.txt
pip install -r requirements-dev.txt  # tests
```

Visualization utilities have their own optional dependencies:

```bash
pip install -r requirements-visualization.txt
```

## 4. Tests and mechanism benchmarks

Current development-environment verification: **22 tests passed** with `python -m pytest -q`; `python -m compileall -q .` also completed successfully. These checks cover implementation contracts and integration, not evidence of task-level superiority.

Run the test suite:

```bash
python -m pytest -q
```

Run deterministic retrieval/conflict microbenchmarks:

```bash
python benchmarks/run_mosaic_benchmark.py
```

The benchmark reports (a) top-1 retrieval accuracy on clean, noisy-key lookups against a cosine-only top-1 reference, (b) confidence reduction after a deliberate same-address / different-payload collision, and (c) whether a repeated payload variant reuses its existing trace rather than allocating a duplicate. It is explicitly a **mechanism microbenchmark**, not a trained-model leaderboard result.

On the development environment used for this revision (Python 3.13.5, PyTorch 2.10.0 CPU), the recorded run produced:

```json
{
  "benchmark_type": "mechanism_microbenchmark_not_trained_model_evaluation",
  "clean_retrieval": {
    "items": 48,
    "dimension": 64,
    "query_noise_std": 0.08,
    "cosine_top1_accuracy": 1.0,
    "mosaic_topk_accuracy": 1.0
  },
  "conflict_calibration": {
    "slots_after_conflicting_write": 2,
    "ambiguity_mass": 0.35,
    "confidence_before_conflict": 0.6667,
    "confidence_after_conflict": 0.00000848,
    "confidence_drop": 0.66666
  },
  "multivalue_reuse": {
    "slots_after_first_conflict": 2,
    "slots_after_repeating_existing_variant": 2,
    "value_precision_increased": true
  }
}
```

The clean lookup test shows parity with cosine retrieval on an easy synthetic case; the conflict test shows the intended uncertainty response. Neither result establishes higher task accuracy or better language modeling.

A small pre-MQAR-extension CPU probe (single-query setting, one seed, 100 updates, 3 key/value pairs, delay 4, vocabulary 12) reached 13.75% validation accuracy over 320 queries versus a nominal 10% random baseline. This is near chance and is not evidence of a reliable gain. A longer 500-update multi-query probe exceeded the available 180-second CPU execution limit, so no result is reported for it.

## 5. Training

Associative key/value recall is the recommended first task:

```bash
python train.py --task associative --epochs 20 --batch-size 16 \
  --num-pairs 5 --num-queries 5 --delay-len 100
```

Delayed copy:

```bash
python train.py --task copy --epochs 20 --batch-size 16 --delay-len 100
```

Synthetic few-shot label association:

```bash
python train.py --task omniglot --epochs 20 --batch-size 16 --delay-len 100
```

The `omniglot` task is a **symbolic token-level proxy**, not the image-based Omniglot benchmark.

For a fast end-to-end smoke run:

```bash
python train.py --task associative --epochs 1 --batch-size 4 \
  --delay-len 12 --steps-per-epoch 30 --no-save
```

Save the best validation checkpoint (default `checkpoints/mosaic_memnet.pt`):

```bash
python train.py --task associative --epochs 20 --output checkpoints/associative.pt
```

CUDA mixed precision is opt-in:

```bash
python train.py --task associative --amp
```

The associative task creates multiple query events over the same support set. The data loaders return four tensors: `input_seq`, `targets`, `write_mask`, and `write_key_mask`. `-100` target positions are ignored by cross-entropy. `write_mask` controls memory commits; `write_key_mask` captures the key half of a pair. `--num-pairs` and `--num-queries` control support/query counts. This is a compact MQAR-style synthetic task, not a byte-for-byte reproduction of a published benchmark implementation.

## 6. Python API: streaming example

```python
import torch
from config import cfg
from model.memnet import MemNet

model = MemNet(cfg).eval()
with torch.no_grad():
    chunk_1 = torch.randint(0, cfg.model.vocab_size - 2, (1, 64))
    chunk_2 = torch.randint(0, cfg.model.vocab_size - 2, (1, 64))

    logits_1, reconstruction_1, _, state = model(
        chunk_1,
        return_state=True,
    )
    logits_2, reconstruction_2, _, state = model(
        chunk_2,
        memory_state=state,
        return_state=True,
    )
```

`return_attn=True` adds a diagnostics dictionary containing STM/LTM read weights, STM write weights, per-bank confidence, fused retrieval confidence and ambiguity traces.

---

## 7. Research plan and falsifiable claims

The current architecture tests mechanism correctness. The following claims still need controlled experiments:

1. **Conflict splitting should reduce destructive overwrites** on Multi-Query Associative Recall (MQAR) and controlled key-collision tests.
2. **Counterfactual influence should improve memory efficiency** over access-frequency and similarity-only consolidation at a fixed slot budget.
3. **Precision-aware writes should improve retention/plasticity trade-offs** under sequential task shifts versus fixed-rate EMA updates.
4. **Confidence should be calibrated**: errors and ambiguous duplicate-address cases should have lower confidence, including when `topk=1`; measure Brier score, ECE and risk-coverage curves. The current model receives this confidence as an explicit feature, but its predictive calibration still needs training/evaluation.
5. **Two-timescale memory should improve long-delay recall** over STM-only and LTM-only ablations without excessive latency or memory overhead.

Required baselines: vanilla Transformer, original prototype, cosine key/value memory, precision-only memory, conflict splitting without counterfactual influence, and full MOSAIC. Report at least 5 random seeds, accuracy/F1 as appropriate, latency, peak memory, write count, occupied slots and calibration metrics.

See [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md) for formulas, prior-art boundaries and an ablation plan. See [`CHANGELOG.md`](CHANGELOG.md) for revision details.

---

## 8. Related work and novelty boundary

MOSAIC is positioned as a research hypothesis adjacent to, not a replacement for, several active directions:

- [Titans: Learning to Memorize at Test Time (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html) studies neural long-term memory, surprise-based updates and momentum/forgetting.
- [MIRAS / Titans overview (Google Research, 4 Dec 2025)](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/) frames memory through online updates and adaptive forgetting.
- [Palimpsa (ICML 2026)](https://proceedings.mlr.press/v306/bonnet26a.html) addresses interference and stability/plasticity using Bayesian metaplasticity.
- [GradMem (ICML 2026)](https://proceedings.mlr.press/v306/kuratov26a.html) writes context into compact memory tokens using test-time gradient descent and iterative reconstruction.
- [Long Context Modeling with Ranked Memory-Augmented Retrieval (ACL 2026)](https://aclanthology.org/2026.acl-long.162/) studies relevance ranking and pointwise reranking of key/value memories with historical usage signals.
- [MemForest (2026)](https://arxiv.org/abs/2605.23986) studies scalable temporal indexing and efficient memory construction for long-running agents.

Therefore, surprise-gated writing, Bayesian importance, associative retrieval, dual memories and consolidation are **not** claimed as new in isolation. The candidate contribution to investigate is the joint mechanism of (i) content-anchored but context-refined shared read/write addressing, (ii) address/payload compatibility-based multi-hypothesis conflict splitting, (iii) duplicate-variant reuse under a multi-valued address, (iv) query-local confidence using a full-bank best-vs-second-best retrieval-score margin and explicit uncertainty conditioning of the controller, and (v) representation-level leave-one-slot-out influence as a redundancy-aware consolidation signal. This is a hypothesis about the *combination and interaction* of mechanisms, not a claim that each component is unprecedented. A literature review and ablations are mandatory before any novelty claim or paper submission.

---

## 9. Current limitations

- This repository is a small PyTorch research prototype, not a pretrained LLM integration or production memory service.
- No evaluation has been run on LongMemEval, LoCoMo, bAbI, SQuAD, the canonical MQAR benchmark implementation or a real Omniglot image split in this revision. The repository's associative task is a local multi-query synthetic analogue.
- The mechanism microbenchmark is intentionally narrow and does not establish a general performance gain.
- Pair binding currently assumes adjacent key/value token events; richer event schemas need a separate interface.
- The counterfactual score measures representation influence, not actual downstream loss reduction.
- Memory states are explicit Python dataclasses; persistence/versioning and safe multi-tenant storage are not implemented.
- Distributed training and `torch.compile` support are not advertised in this revision; correctness and reproducibility take priority until separately validated.

The intended workflow is: reproduce the unit tests, run the mechanism benchmarks, train synthetic tasks, then implement controlled ablations and external benchmarks before drawing performance conclusions.

## License

MIT. See [LICENSE](LICENSE).
