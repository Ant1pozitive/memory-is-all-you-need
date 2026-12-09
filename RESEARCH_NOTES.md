# MOSAIC — Research Notes

## Executive hypothesis

A memory system should distinguish **address match**, **payload compatibility**, **uncertainty**, and **unique retrieval contribution**. A slot that is repeatedly activated is not necessarily valuable: it may be redundant, ambiguous, stale or harmful. MOSAIC tests whether an explicit key/value representation plus conflict-aware precision updates and leave-one-slot-out influence can improve retention and memory efficiency at a fixed capacity.

This is a candidate research direction, not a verified breakthrough. Component-level prior art exists for test-time memory updates, Bayesian importance, associative key/value storage, confidence estimation and memory consolidation.

## Architecture in this revision

### 1. Content-anchored, context-refined addresses

The controller forms a shared address for reading and writing:

\[k_t = W_c e(x_t) + \sigma(g) W_h h_t, \quad g_{init}=-2.\]

The content projection is the stable anchor; a lower-gain context residual allows contextual disambiguation without making the same token's address depend entirely on the current controller state. Query and write use the same address, avoiding a train/write vs. read projection mismatch. This needs ablation against content-only and context-only addressing.

### 2. Per-slot state

For every STM/LTM slot `i`, the state contains:

- key mean \(k_i\), payload mean \(v_i\);
- per-dimension key and value precisions \(P_i^k, P_i^v\);
- occupancy, age, EMA counterfactual influence and ambiguity.

Unlike an opaque combined vector, this representation gives separate control over addressing and returned content.

### 3. Precision-aware write update

For a compatible address/payload pair, an observation with precision \(P_{obs}\) updates each dimension using:

\[
\kappa_i = P_{obs}/(P_i+P_{obs}),\qquad
\mu_i' = \mu_i + \kappa_i(x-\mu_i),\qquad
P_i'=P_i+P_{obs}.
\]

For a new address, an empty slot is allocated; if the address is close but the payload is incompatible, a new slot is allocated rather than destructively overwriting the old value. The original slot and the new slot both receive ambiguity metadata.

**Hypothesis:** conflict splitting reduces destructive interference when keys collide or when a fact changes over time.

**Failure condition:** at equal capacity, conflict splitting does not improve exact-match accuracy or calibration, or the extra duplicates reduce useful capacity more than they improve retention.

### 4. Retrieval and uncertainty

Sparse top-k retrieval uses cosine address match, log precision and ambiguity penalty:

\[
s_i(q)=\beta\cos(q,k_i)+\eta\log P_i-\lambda_a A_i.
\]

Confidence is a product of (a) attention concentration within the selected top-k, (b) a full-bank best-vs-second-best retrieval-score margin, (c) positive address evidence, (d) precision of the selected records, and (e) an exponential ambiguity penalty. The full-bank margin matters when `topk=1`: a single selected item has softmax weight 1 even if another address is nearly tied. Precision is query-local so unrelated uncertain slots do not lower confidence for a clean match. STM/LTM outputs are fused proportionally to confidence, and the bounded confidence scalar is explicitly fed to both the prediction head and the next recurrent controller step.

**Hypothesis:** ambiguous or poorly supported retrieval should be less confident than a clean unique match, including when the configured sparse retrieval has `topk=1`; an explicit confidence channel should let the predictor learn to discount ambiguous content.

**Failure condition:** confidence does not predict answer correctness or does not improve risk-coverage, Brier score or expected calibration error over simpler confidence baselines; alternatively, the predictor ignores the confidence feature.

### 5. Leave-one-slot-out representation influence

For each queried slot, compute the read after removing that slot and renormalizing remaining attention. Its counterfactual influence is:

\[
I_i=w_i\,\|r-r_{-i}\|\,\max(0,\cos(q,k_i)).
\]

The EMA of this influence replaces raw access frequency in consolidation utility. Slots that are used but redundant should receive less credit than slots that uniquely affect the retrieved representation.

**Important limitation:** this is not a counterfactual task-loss metric. It does not prove that removing a memory worsens the model's final answer. A stronger future experiment should estimate downstream loss deltas using supervised labels or a learned value estimator, with the additional compute explicitly measured.

**Hypothesis:** representation-influence consolidation preserves a more diverse set of useful traces than frequency-only or similarity-only consolidation.

**Failure condition:** it offers no advantage over frequency/recency at matched memory budget, or introduces unacceptable compute/latency overhead.

### 6. Dual timescale memory

STM receives online writes. High-utility traces are merged into LTM through the same precision-aware update. The memory state is passed explicitly through the forward call; it is no longer hidden in mutable module attributes. This isolates streams/batch items and enables chunked inference.

## Relation to prior art (known as of 9 Dec 2026)

- **Titans (NeurIPS 2025)**: neural long-term memory, surprise-based writing, momentum and adaptive forgetting. MOSAIC does not claim surprise-driven writing as new.
- **MIRAS (Google Research, Dec 2025)**: a framework for online memory update/forgetting design choices. MOSAIC should be compared against MIRAS-style update families.
- **Palimpsa (ICML 2026)**: Bayesian metaplasticity addresses interference and stability/plasticity in attention-based associative memory. MOSAIC's precision state and conflict splitting are directly adjacent; the difference must be established experimentally, not asserted.
- **GradMem (ICML 2026)**: context-to-memory writing by test-time gradient descent and iterative reconstruction. MOSAIC uses forward online state updates instead; a fair comparison is needed.
- **MemForest (2026)**: temporal indexing and efficient memory lifecycle for long-running LLM agents. It operates at a different system granularity but is relevant for system-level comparisons.
- **ERMAR (ACL 2026)** applies relevance ranking and pointwise reranking to key/value memory with historical usage signals. MOSAIC does not yet include a learned reranker; the proposed distinction is local ambiguity calibration and branch-preserving conflicting payloads, which must be tested against ranked retrieval.
- **Long-horizon agent memory** increasingly combines episodic records with structured relational memory. MOSAIC is currently a vector-memory architecture, not a semantic/relational fact store.

References:

1. Titans: https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html
2. MIRAS overview: https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/
3. Palimpsa: https://proceedings.mlr.press/v306/bonnet26a.html
4. GradMem: https://proceedings.mlr.press/v306/kuratov26a.html
5. MemForest: https://arxiv.org/abs/2605.23986
6. ERMAR: https://aclanthology.org/2026.acl-long.162/

## Required ablations

| Variant | Content/context address | Precision state | Conflict split | Full-bank margin + confidence channel | Consolidation signal | Dual timescale |
|---|---:|---:|---:|---|---:|
| A: cosine KV | content-only | no | no | no | none | no |
| B: precision-only | content-only | yes | no | no | none | no |
| C: split-only | content-only | no | yes | no | none | no |
| D: influence-only | content-only | no | no | no | leave-one-out | no |
| E: dual-store baseline | content-only | optional | no | no | access frequency | yes |
| F: split + precision | content/context | yes | yes | no | access frequency | yes |
| G: calibrated conflict memory | content/context | yes | yes | yes | access frequency | yes |
| H: full MOSAIC | content/context | yes | yes | yes | leave-one-out | yes |

For a publication-quality study, all variants must share the same controller, parameter count where possible, effective memory capacity, optimizer, training tokens and evaluation queries.

## Experimental protocol

1. **Mechanism correctness:** unit tests for empty read, sparse normalized weights, exact address, compatible updates, conflicts, batch isolation, streaming state and consolidation.
2. **Synthetic associative recall:** the repository now supports multiple queries over one stored support set, but remains a compact local analogue rather than canonical MQAR. Next sweep variable key counts, query counts, random distractors, query delays, key collisions, value changes and loads beyond STM capacity; then reproduce the canonical MQAR protocol.
3. **Continual-learning stress:** sequential tasks with recurring keys, context-conditioned conflicting values and distribution shifts. Measure backward/forward transfer and forgetting.
4. **Long-context evaluations:** MQAR first; then LongMemEval/LoCoMo only after implementing appropriate text extraction, temporal/relational memory and a common LLM backbone.
5. **Metrics:** exact match/accuracy, F1, Brier score, ECE, risk-coverage, retrieval hit@k, write/merge/split counts, active slots, bytes per token, latency and peak memory.
6. **Statistical discipline:** at least five independent seeds, report mean and standard deviation or confidence intervals, retain failed runs, and compare at equal memory/token budgets.

## What has actually been run in this revision

- Unit/integration tests: 22 tests pass with `python -m pytest -q` in the development environment.
- Static syntax check: `python -m compileall -q .` completes successfully.
- Mechanism microbenchmark: 48 clean noisy-key lookups returned 100% top-1 for both cosine-only and MOSAIC (an intentionally easy parity check, not a gain); the deliberately conflicting write split into two slots and reduced confidence from approximately 0.667 to 0.0000085. Repeating an already-stored conflicting payload variant reuses the second slot rather than allocating a third.
- Before the multi-query extension, a small 100-update CPU single-query associative-recall probe (one seed, 3 pairs, delay 4, vocabulary 12, 16-dimensional controller) reached 13.75% validation accuracy over 320 queries versus a nominal 10% random choice among ten value symbols. This is near chance and is not reliable evidence of learning; the new multi-query mode needs its own multi-seed evaluation.
- One 30-step CPU smoke run at the default model width also completed end-to-end but remained near chance. This verifies execution only, **not** convergence or superiority.

No external benchmark or claim of improved accuracy is made.
