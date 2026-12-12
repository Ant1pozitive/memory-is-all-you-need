# Research Notes: Recursive Predictive-State Memory (RPSM)

**Status:** experimental architecture and mathematical programme.  
**Do not interpret this document as a claim of a proven research breakthrough or state-of-the-art performance.**

## 1. Problem statement

Let `H_t` be the history available before time `t`, `X_t` the next observed event, `Q` a future query/experiment, and `Y` its answer. A memory encoder produces a state `M_t = E(H_t)` and a recurrent updater produces

$$
M_{t+1}=U(M_t,X_t).
$$

The aim is to minimize predictive information lost by compression while ensuring that the compressed state remains useful after further updates. A representation that predicts current queries but cannot be updated correctly may merge histories that will become distinguishable later.

The desired exact properties are:

1. **Predictive sufficiency:** all future experiments of interest have the same conditional distribution given the full history or memory state.
2. **Update closure:** the sufficient state can be updated after a new observation without recovering the original history.
3. **Controlled approximation:** any predictive error is measured at each update and related to finite-horizon sequence error.
4. **Capacity constraint:** the memory footprint is bounded or grows according to a declared capacity policy.

These properties are distinct. RPSM is a learned approximation to them, not an exact construction for arbitrary language streams.

## 2. Predictive equivalence and minimum exact state

Let `E` be a set of finite future experiments/continuations and define

$$
\Psi_h(e)=P(e\mid h),\qquad e\in E.
$$

Define predictive equivalence by

$$
h_1\sim h_2\iff \Psi_{h_1}(e)=\Psi_{h_2}(e)\quad\forall e\in E.
$$

### Proposition 1 — every exact memory refines predictive equivalence

If a deterministic memory representation `M(h)` is exact for every experiment in `E`, then

$$
M(h_1)=M(h_2)\implies h_1\sim h_2.
$$

**Proof.** Suppose `M(h_1)=M(h_2)`. A predictor that receives only the memory state and an experiment must return the same output distribution for both histories. Exactness then gives `P(e|h_1)=P(e|h_2)` for every `e` in `E`, hence `h_1~h_2`. `□`

The quotient space of histories by `~` is therefore the minimal exact predictive state, up to invertible relabelling, when the experiment set is fixed and its predictive distributions are representable. It can still be infinite or intractably large.

## 3. Exact recursive update of a predictive state

Assume the state stores all probabilities `S_h(e)=P(e|h)` for continuations `e` in a set closed under prefixing by any possible new observation `x`. For `P(x|h)>0`, the chain rule gives

$$
S_{hx}(e)=P(e\mid h,x)=\frac{P(xe\mid h)}{P(x\mid h)}
=\frac{S_h(xe)}{S_h(x)}.
$$

This defines an exact update operator on the full predictive state. If observations are action-conditioned, the test set and update operator must include the actions/controls as well as observations; ordinary passive next-token prediction is the special case without external actions.

This result is exact but does not by itself provide a compact neural parameterization. The state may need infinitely many continuation probabilities, and the update is only closed if the representation retains every required `S_h(xe)` and the denominator is nonzero.

## 4. Predictive Hankel rank and restricted finite-dimensional models

For a finite alphabet and a weighted sequence process, define a predictive Hankel matrix indexed by prefixes `u` and suffixes `v`:

$$
H(u,v)=P(uv).
$$

For rational formal series / weighted automata under the standard finite-rank assumptions, the rank of the Hankel matrix characterizes the minimal dimension of a linear realization. This gives an exact complexity notion for that restricted class of processes.

It does **not** prove that arbitrary natural-language histories admit a small exact finite-dimensional state. Nor does an empirical low rank on a sampled matrix certify low rank over all possible strings. In practical systems one estimates a truncated rank on a finite sample and obtains an approximation, not a universal exact state.

## 5. No finite universal exact memory for arbitrary associative tables

Consider `N` keys and `K` possible values. The number of possible deterministic mappings is `K^N`. If every mapping must be recoverable exactly by future queries, distinct mappings require distinct memory states. Therefore at least

$$
\log_2(K^N)=N\log_2K
$$

bits are necessary. This simple lower bound rules out a fixed-size exact memory for arbitrary unbounded key/value histories. Any practical fixed-size design must assume structure, restrict the query set, tolerate error, or evict information.

## 6. Finite-horizon approximation bound

Let `P_t(.|H_{<t})` be the true next-event conditional and `Q_t(.|M_{t-1},X_{<t})` be the approximation induced by the recurrent memory. Suppose for each step

$$
\mathbb{E}_{H_{<t}} \left[
D_{\mathrm{KL}}\left(
P_t(\cdot\mid H_{<t})
\;\Vert\;
Q_t(\cdot\mid M_{t-1},X_{<t})
\right)
\right] \le \epsilon_t,
$$

where the expectation is under the true history distribution and both conditionals are evaluated on the same prefixes. By the chain rule for KL, the expected joint-sequence KL over horizon `T` is bounded by

$$
\mathbb E\left[D_{KL}(P(X_{1:T})\Vert Q(X_{1:T}))\right]
\leq\sum_{t=1}^T\epsilon_t.
$$

Applying Pinsker to the corresponding joint distributions gives a total-variation bound no larger than

$$
\sqrt{\frac12\sum_{t=1}^T\epsilon_t}.
$$

This is a distribution-averaged finite-horizon statement. It does not imply a uniform guarantee for unseen adversarial queries, distribution shift, or an inaccurately estimated teacher.

## 7. RPSM implementation

The current implementation uses:

### 7.1 Recurrent core

A GRUCell updates the learned state on every observed event. The current controller state and previous memory read are projected into a recurrent update. An innovation vector compares the incoming event representation to a learned prediction from the previous core state.

### 7.2 Adaptive associative basis

Each head has a bounded bank of key/value traces. Retrieval uses normalized key similarity, an age penalty, and sparse top-k weights. Writing merges a compatible key/value pair, allocates a new slot when a key matches but the value conflicts, or evicts the least-supported slot when capacity is exhausted.

### 7.3 Residual ring

Large prediction innovations and evicted trace aggregates can be stored in a bounded ring. This is a lossy residual channel; it cannot guarantee recovery of everything evicted.

### 7.4 Predictive-closure distillation

At each position, the student predicts using its recurrent memory state. A causal full-context teacher uses the same Transformer controller weights but processes the prefix with a causal mask and zero external-memory read. The stop-gradient teacher distribution is compared to the student distribution by KL divergence.

The teacher is a reference model, not ground truth. It is only as good as the shared Transformer controller and its training. Closure KL is therefore a distillation surrogate, not a direct estimate of the true conditional distribution.

### 7.5 Counterexample-guided basis refinement

When teacher/student KL exceeds a threshold on supervised positions, the probability residual is projected into the memory value dimension and inserted as a forced expansion trace. A separate method `find_counterexample` searches a supplied finite token set (all vocabulary IDs by default) for the token with maximum disagreement against the full-context teacher. `refine_with_counterexample` inserts the corresponding correction if the threshold is exceeded.

This is inspired by counterexample-guided abstraction refinement, but it is not a formal CEGAR algorithm: the query search is finite, the correction is learned, the basis is bounded, and eviction can remove earlier traces.

### 7.6 Paired counterfactual training

`CounterfactualBranchingDataset` returns one support prefix and two different updates to the same key. `MemNet.forward_counterfactual_branches` processes the prefix once, clones the state, and runs both branches independently. Both branches receive the same future query keys. The training objective averages task losses and closure losses across branches. This explicitly tests that alternate futures remain separate after a shared past.

## 8. Training objective

For a normal RPSM batch the objective is

$$
L=L_{task}+\lambda_c L_{closure}+\lambda_r L_{basis}.
$$

For a paired counterfactual batch, task and closure losses are averaged over both branches.

`L_closure` is the masked tokenwise KL from the causal full-context teacher to the memory-conditioned student. `L_basis` is the fraction of active basis slots at the end of the sequence. It is a simple occupancy penalty, **not** a direct estimate of mutual information, entropy, or optimal rate-distortion.

The training code reports task loss separately from the combined objective so validation task loss is not confused with auxiliary regularization.

## 9. Falsifiable hypotheses

### H1 — update closure

At the same memory budget, RPSM trained with closure supervision should have lower future-query KL after sequences of updates than the same model with `lambda_closure=0`.

**Falsification:** no statistically meaningful reduction over multiple seeds and multiple update depths, or an increase in downstream task error.

### H2 — counterfactual branch separation

Given a shared prefix and two conflicting updates, the two forked states should maintain distinct predictions for the changed key while preserving predictions for unchanged keys.

**Falsification:** branch predictions collapse, cross-contaminate, or degrade unchanged-key recall compared with independent full-context references.

### H3 — counterexample-guided refinement

Searching a candidate query set for maximum teacher/student divergence and applying a bounded correction should reduce divergence on held-out queries from the same predictive distinction.

**Falsification:** improvement is limited to the exact selected token, fails to transfer to related held-out queries, or causes interference on unrelated queries.

### H4 — adaptive capacity

Allowing basis expansion when closure residuals are large should improve quality at a given average active-slot budget compared with fixed-capacity/no-expansion controls.

**Falsification:** no improvement over matched compute/memory, or gains disappear after accounting for the extra slots/updates.

### H5 — residual utility

A bounded residual ring should reduce the damage from basis eviction on repeated or delayed retrieval.

**Falsification:** no measurable improvement versus eviction without residual storage at equal state bytes.

## 10. Required experimental protocol

A credible architecture comparison must include:

- matched training data, sequence lengths, optimizer schedule, parameter budgets, and ideally measured FLOPs;
- at least five independent seeds for pilot work, with more seeds for final claims;
- mean, standard deviation, confidence intervals, and per-seed outputs;
- validation on held-out key/value combinations and held-out update sequences;
- increasing delay, number of pairs, number of updates, and branching factor;
- full-context Transformer as an information upper reference;
- limited-context Transformer, MOSAIC, PPM, and available modern memory baselines;
- ablations for closure loss, counterexample expansion, residual ring, basis size, and branch training;
- latency and actual state bytes, not just slot counts.

Current validation is an integration/mechanism check only. No state-of-the-art or general superiority claim is supported yet.

## 11. Literature pointers

These works establish related foundations; the RPSM implementation should not be described as having invented predictive-state representations, Hankel-rank theory, RLS, or counterexample-guided refinement.

1. Littman & Sutton, **Predictive Representations of State** (NeurIPS 2001): https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html
2. Singh, James & Rudary, **Learning Predictive State Representations** (ICML 2003): https://mlanthology.org/icml/2003/singh2003icml-learning/
3. Balle et al., **Spectral Learning of General Weighted Automata via Constrained Matrix Completion** (NeurIPS 2012): https://proceedings.neurips.cc/paper_files/paper/2012/file/700fdb2ba62d4554dc268c65add4b16e-Paper.pdf
4. NeurIPS 2022, **Neural Abstractions** (related learned state abstraction work): https://proceedings.neurips.cc/paper_files/paper/2022
5. CEGAR is a general verification/refinement methodology; RPSM only borrows the high-level counterexample-driven refinement pattern and does not inherit formal verification guarantees.

## 12. Honest status

- Predictive equivalence and the update identity are exact mathematical statements under their stated definitions.
- The finite-rank/Hankel result applies to restricted weighted-sequence models.
- The sequence KL bound requires the stated conditional-KL assumptions under the same true prefix distribution.
- The current RPSM code is a learned approximation, not an exact minimal predictive state.
- The finite-vocabulary search is exhaustive only over the supplied candidates.
- The paired branch task is a synthetic research benchmark, not a real-world memory benchmark.
- Passing tests proves tested implementation invariants, not scientific superiority.
