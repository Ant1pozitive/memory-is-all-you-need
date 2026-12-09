# Changelog

## Research architecture revision — MOSAIC

- Added `model/associative_memory.py` with explicit key/value memory slots, per-dimension precision, Bayesian/Kalman-style compatible writes, multi-valued conflict splitting, sparse retrieval, confidence calibration and STM-to-LTM consolidation.
- Added leave-one-slot-out representation influence as the memory-utility statistic used by consolidation.
- Improved multi-value addressing: search all address-compatible candidates for a payload-compatible trace before allocating a new branch; repeated variants now reuse their own trace.
- Calibrated retrieval with a best-vs-second-best margin across the full bank and selected-slot precision; unrelated low-precision slots no longer depress query confidence.
- Added explicit fused-confidence input to the prediction head and recurrent controller state, plus confidence traces in diagnostics.
- Reworked the controller to use the correct token position, a shared content-anchored/context-refined read/write key, and a prediction after the current token's memory read.
- Made memory state explicit and stream-local with `MOSAICState`, including chunked continuation and pending key/value binding.
- Added `write_mask` and `write_key_mask` to the synthetic tasks so query/distractor tokens do not pollute memory and adjacent key/value events can be bound.
- Repaired the synthetic dataset interfaces, deterministic validation samples, query labels and token-level Omniglot proxy semantics.
- Replaced the stale training API with a single train/evaluate loop, quick smoke-test options and checkpoint saving.
- Rebuilt tests (22 passing in the development environment), added deterministic retrieval/conflict/multi-value microbenchmarks, updated README/research notes and refreshed the notebook.
- Kept the original `model/memory_bank.py` as a historical reference; `MemNet` now uses MOSAIC by default.
