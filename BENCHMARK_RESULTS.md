# Benchmark and Validation Results

**Release:** RPSM implementation with MOSAIC and PPM selectable baselines.  
**Environment:** Python 3.13, PyTorch 2.10.0 CPU.  
**Interpretation:** these are correctness/integration checks and tiny smoke runs. They are not a performance leaderboard.

## 1. Automated tests

Command:

```bash
python -m pytest -q
```

Result:

```text
58 passed
```

The tests cover:

- original dataset and memory behavior;
- MOSAIC and PPM availability;
- PPM posterior algebra and primal/dual consistency;
- RPSM empty-state safety, key/value retrieval, conflicting updates, masks, gradients, and bounded state;
- full-sequence versus chunked RPSM equivalence;
- causal-teacher future-token invariance;
- paired counterfactual dataset construction;
- prefix-state cloning and branch isolation;
- paired branch train/validation integration.

Syntax check:

```bash
python -m compileall -q .
```

Result: completed successfully.

## 2. RPSM mechanism benchmark

Command:

```bash
python benchmarks/run_rpsm_benchmark.py --seed 31415 --basis-slots 32 --residual-slots 4
```

Observed output:

| Metric | Value |
|---|---:|
| Candidate tokens searched | 24 |
| Worst candidate token | 14 |
| Maximum teacher/student KL | 0.2703613 |
| Minimum candidate KL | 0.0488175 |
| Counterexample threshold | 0.10 |
| Refinement insertions | 4 |
| Active basis before refinement | 24 |
| Active basis after refinement | 28 |
| Total basis capacity | 128 |
| Residual ring capacity | 4 |
| Full vs streamed max logit absolute error | 0.0 |
| Full vs streamed max recurrent-core absolute error | 0.0 |

The candidate search is exhaustive only over the configured 24-token vocabulary. The zero streaming discrepancy is for this deterministic CPU test/configuration and is not a general numerical guarantee for all devices, dtypes, dropout modes, or positional lengths.

## 3. Training smoke tests

### RPSM paired counterfactual task

Command:

```bash
python train.py --task counterfactual --architecture rpsm --epochs 1 \
  --batch-size 2 --num-pairs 3 --num-queries 2 --delay-len 3 \
  --steps-per-epoch 2 --no-save --basis-slots 12 --residual-slots 4
```

Observed:

| Metric | Train | Validation |
|---|---:|---:|
| Task loss | 2.8766 | 3.0506 |
| Combined objective | 2.8934 | — |
| Closure KL | 0.1458 | 0.1543 |
| Accuracy | 0.1250 | 0.0000 |

This is a two-minibatch paired-branch smoke run. Its accuracy is not meaningful evidence of task performance.

### PPM and MOSAIC backend smoke tests

Both `--architecture predictive_bayes` and `--architecture mosaic` completed one train and one validation step on the associative-recall task without runtime errors. Validation accuracy was 0.0 in these one-step checks; no comparison claim follows.

## 4. What these results establish

They establish that:

- RPSM imports and runs end-to-end;
- the paired counterfactual training path executes and backpropagates;
- a shared prefix state can be cloned into two continuations;
- the recurrence is chunk-consistent in the tested deterministic setup;
- the finite candidate search can identify a teacher/student disagreement;
- bounded basis refinement can insert correction traces;
- PPM and MOSAIC remain executable backends.

They do **not** establish that:

- RPSM outperforms MOSAIC, PPM, Titans, ATLAS, DeltaNet, or other modern memory systems;
- the learned recurrent state is a minimal predictive state;
- the basis expansion generalizes beyond the candidate queries used to find the counterexample;
- a fixed-size state can preserve arbitrary unbounded histories;
- RPSM solves long-context memory on real datasets.

## 5. Recommended next evaluation

Use at least five seeds initially, then scale up for claims. Compare RPSM against MOSAIC and PPM with matched model/controller sizes, training examples, optimizer steps, sequence lengths, and memory-state bytes. Report both accuracy and closure KL across increasing update depth, delay, number of keys, and branch count. Add an external long-term memory benchmark before making real-world claims.
