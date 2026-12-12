"""Transformer controller with RPSM, PPM and MOSAIC memory backends."""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

from .associative_memory import MOSAICMemory, MOSAICState
from .controller import TransformerController
from .predictive_memory import PredictiveMemoryState, PredictivePosteriorMemory
from .rpsm import RPSMState, RecursivePredictiveStateMemory


MemoryState = Union[MOSAICState, PredictiveMemoryState, RPSMState]


class MemNet(nn.Module):
    """Memory-augmented sequence model.

    ``rpsm`` is the default research backend.  It maintains a recurrent core, a
    bounded adaptive predictive basis and a bounded residual ring.  A causal
    full-context teacher provides optional predictive-closure supervision.

    ``predictive_bayes`` and ``mosaic`` remain available as comparison baselines.
    Pass ``memory_state`` to continue a stream across chunks.  A state can be
    cloned to fork counterfactual branches.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        architecture = getattr(cfg.memory, "architecture", "rpsm")
        self.architecture = architecture
        self.uses_predictive_memory = architecture == "predictive_bayes"
        self.uses_rpsm = architecture == "rpsm"

        if architecture == "predictive_bayes":
            self.memory = PredictivePosteriorMemory(
                dim=cfg.memory.dim,
                heads=cfg.memory.heads,
                feature_dim=cfg.memory.feature_dim,
                prior_variance=cfg.memory.prior_variance,
                prior_shape=cfg.memory.prior_shape,
                prior_predictive_variance=cfg.memory.prior_predictive_variance,
            )
        elif architecture == "mosaic":
            self.memory = MOSAICMemory(cfg)
        elif architecture == "rpsm":
            self.memory = RecursivePredictiveStateMemory(
                dim=cfg.memory.dim,
                heads=cfg.memory.heads,
                event_dim=cfg.model.embed_dim,
                basis_slots=cfg.memory.rpsm_basis_slots,
                residual_slots=cfg.memory.rpsm_residual_slots,
                topk=cfg.memory.topk,
                match_threshold=cfg.memory.rpsm_match_threshold,
                value_match_threshold=cfg.memory.rpsm_value_match_threshold,
                surprise_threshold=cfg.memory.rpsm_surprise_threshold,
                age_penalty=cfg.memory.rpsm_age_penalty,
                counterexample_threshold=cfg.memory.rpsm_counterexample_threshold,
            )
            self.counterexample_projection = nn.Linear(
                cfg.model.vocab_size, cfg.memory.dim, bias=False
            )
        else:
            raise ValueError(
                f"Unknown memory architecture {architecture!r}; expected "
                "'rpsm', 'predictive_bayes' or 'mosaic'"
            )

        self.controller = TransformerController(
            vocab_size=cfg.model.vocab_size,
            embed_dim=cfg.model.embed_dim,
            hidden_dim=cfg.model.hidden_dim,
            mem_dim=cfg.memory.dim,
            n_heads=cfg.memory.heads,
            num_layers=cfg.model.num_layers,
            num_heads_attn=cfg.model.num_heads_attn,
            max_seq_len=cfg.model.max_seq_len,
        )
        self.hallucination_head = nn.Linear(cfg.memory.dim, cfg.model.embed_dim)

    def forward_counterfactual_branches(
        self,
        prefix: torch.Tensor,
        branch_a: torch.Tensor,
        branch_b: torch.Tensor,
        prefix_write_mask: torch.Tensor,
        prefix_write_key_mask: torch.Tensor,
        branch_a_write_mask: torch.Tensor,
        branch_a_write_key_mask: torch.Tensor,
        branch_b_write_mask: torch.Tensor,
        branch_b_write_key_mask: torch.Tensor,
        target_a: torch.Tensor,
        target_b: torch.Tensor,
        compute_closure: bool = True,
    ) -> dict[str, object]:
        """Run two mutually exclusive futures from one shared RPSM prefix.

        The prefix is encoded once. Its predictive state is cloned without
        detaching the graph, then each continuation updates an independent copy.
        When closure supervision is enabled, each branch is distilled against a
        causal full-context teacher over ``prefix + branch``.
        """
        if not self.uses_rpsm:
            raise RuntimeError(
                "counterfactual branch execution is currently implemented for RPSM only"
            )
        batch_size = prefix.shape[0]
        if prefix.ndim != 2 or branch_a.ndim != 2 or branch_b.ndim != 2:
            raise ValueError("prefix and branches must have shape [B,T]")
        if branch_a.shape != branch_b.shape or branch_a.shape[0] != batch_size:
            raise ValueError("counterfactual branches must have identical [B,T] shapes")
        if prefix_write_mask.shape != prefix.shape or prefix_write_key_mask.shape != prefix.shape:
            raise ValueError("prefix write masks must match prefix shape")
        branch_masks = (
            (branch_a_write_mask, branch_a_write_key_mask),
            (branch_b_write_mask, branch_b_write_key_mask),
        )
        for write_mask, key_mask in branch_masks:
            if write_mask.shape != branch_a.shape or key_mask.shape != branch_a.shape:
                raise ValueError("branch write masks must match branch shape")
        if target_a.shape != branch_a.shape or target_b.shape != branch_b.shape:
            raise ValueError("branch targets must match branch shape")

        _, _, _, shared_state = self.forward(
            prefix,
            write_mask=prefix_write_mask,
            write_key_mask=prefix_write_key_mask,
            return_state=True,
        )
        branch_results = []
        for branch, target, write_mask, key_mask in (
            (branch_a, target_a, *branch_masks[0]),
            (branch_b, target_b, *branch_masks[1]),
        ):
            result = self.forward(
                branch,
                memory_state=shared_state.clone(),
                write_mask=write_mask,
                write_key_mask=key_mask,
                return_attn=True,
                return_state=True,
                compute_closure=compute_closure,
                closure_mask=target != -100,
                teacher_prefix=prefix if compute_closure else None,
            )
            branch_results.append(result)

        logits_a, recon_a, aux_a, state_a = branch_results[0]
        logits_b, recon_b, aux_b, state_b = branch_results[1]
        return {
            "logits_a": logits_a,
            "logits_b": logits_b,
            "reconstruction_a": recon_a,
            "reconstruction_b": recon_b,
            "auxiliary_a": aux_a or {},
            "auxiliary_b": aux_b or {},
            "state_a": state_a,
            "state_b": state_b,
            "shared_state": shared_state,
        }

    @torch.no_grad()
    def find_counterexample(
        self,
        history: torch.Tensor,
        memory_state: RPSMState,
        candidates: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Exhaustively search a finite candidate set for closure disagreement.

        For each candidate next token, compare the state-only prediction with
        the causal full-history teacher.  The highest-KL candidate is returned
        with the query address and a latent teacher-minus-student correction.
        This is exact only over the supplied finite candidate set.
        """
        if not self.uses_rpsm:
            raise RuntimeError("counterexample search is currently available only for RPSM")
        if history.ndim != 2 or history.shape[1] != memory_state.steps:
            raise ValueError("history must have shape [B,T] with T == memory_state.steps")
        if history.shape[1] + 1 > self.cfg.model.max_seq_len:
            raise ValueError("history plus candidate exceeds controller max_seq_len")
        batch_size = history.shape[0]
        if candidates is None:
            candidates = torch.arange(self.cfg.model.vocab_size, device=history.device)
        candidates = candidates.to(device=history.device, dtype=torch.long).flatten()
        if candidates.numel() == 0:
            raise ValueError("candidates must contain at least one token")
        if (candidates < 0).any() or (candidates >= self.cfg.model.vocab_size).any():
            raise ValueError("candidate token id is outside the vocabulary")

        beta_read = F.softplus(self.controller.beta_read).clamp(1.0, 30.0)
        all_kl = []
        all_keys = []
        all_corrections = []
        all_teacher_logits = []
        all_student_logits = []
        previous_mode = self.training
        self.eval()
        try:
            for token_id in candidates:
                token = token_id.view(1, 1).expand(batch_size, 1)
                controller_state, read_key, _, _, _ = self.controller(
                    token,
                    memory_state.last_read,
                    memory_state.last_confidence,
                    position_offset=memory_state.steps % self.cfg.model.max_seq_len,
                )
                read_vec, confidence, _, _ = self.memory.read(
                    memory_state, read_key, beta_read
                )
                student_logits = self.controller.predict(
                    controller_state, read_vec, confidence
                )
                teacher_logits = self.controller.full_context_logits(
                    torch.cat([history, token], dim=1)
                )[:, -1]
                teacher_probs = torch.softmax(teacher_logits.float(), dim=-1)
                student_probs = torch.softmax(student_logits.float(), dim=-1)
                divergence = F.kl_div(
                    student_probs.clamp_min(1e-8).log(), teacher_probs, reduction="none"
                ).sum(dim=-1)
                correction = self.counterexample_projection(
                    teacher_probs - student_probs
                )
                all_kl.append(divergence)
                all_keys.append(read_key)
                all_corrections.append(
                    correction.unsqueeze(1).expand(-1, self.cfg.memory.heads, -1)
                )
                all_teacher_logits.append(teacher_logits)
                all_student_logits.append(student_logits)
        finally:
            self.train(previous_mode)

        kl = torch.stack(all_kl, dim=1)  # [B,C]
        best_index = kl.argmax(dim=1)
        batch_indices = torch.arange(batch_size, device=history.device)
        keys = torch.stack(all_keys, dim=1)[batch_indices, best_index]
        corrections = torch.stack(all_corrections, dim=1)[batch_indices, best_index]
        teacher = torch.stack(all_teacher_logits, dim=1)[batch_indices, best_index]
        student = torch.stack(all_student_logits, dim=1)[batch_indices, best_index]
        selected_tokens = candidates[best_index]
        return {
            "token": selected_tokens,
            "kl": kl[batch_indices, best_index],
            "candidate_kl": kl,
            "read_key": keys,
            "correction_values": corrections,
            "teacher_logits": teacher,
            "student_logits": student,
        }

    @torch.no_grad()
    def refine_with_counterexample(
        self, memory_state: RPSMState, counterexample: dict[str, torch.Tensor]
    ) -> tuple[RPSMState, dict[str, torch.Tensor]]:
        """Expand the predictive basis if the selected counterexample exceeds threshold."""
        if not self.uses_rpsm:
            raise RuntimeError("counterexample refinement is currently available only for RPSM")
        mask = self.memory.counterexample_mask(counterexample["kl"])
        updated, diagnostics = self.memory.expand_from_counterexample(
            memory_state,
            counterexample["read_key"],
            counterexample["correction_values"],
            mask,
        )
        return updated, diagnostics

    def forward(
        self,
        input_seq: torch.Tensor,
        return_attn: bool = False,
        memory_state: Optional[MemoryState] = None,
        write_mask: Optional[torch.Tensor] = None,
        write_key_mask: Optional[torch.Tensor] = None,
        return_state: bool = False,
        compute_closure: bool = False,
        closure_mask: Optional[torch.Tensor] = None,
        teacher_prefix: Optional[torch.Tensor] = None,
    ):
        if input_seq.ndim != 2:
            raise ValueError("input_seq must have shape [batch, sequence]")
        batch_size, sequence_length = input_seq.shape
        if sequence_length == 0:
            raise ValueError("input_seq must contain at least one token")

        if memory_state is None:
            state = self.memory.initial_state(
                batch_size=batch_size,
                device=input_seq.device,
                dtype=self.controller.embed.weight.dtype,
            )
        else:
            if memory_state.last_read.shape[0] != batch_size:
                raise ValueError("memory_state batch size does not match input_seq")
            state = memory_state

        if write_mask is None:
            write_mask = torch.ones(
                batch_size, sequence_length, device=input_seq.device, dtype=torch.bool
            )
        else:
            if write_mask.shape != input_seq.shape:
                raise ValueError("write_mask must have the same [B,T] shape as input_seq")
            write_mask = write_mask.to(device=input_seq.device, dtype=torch.bool)

        if write_key_mask is None:
            write_key_mask = torch.zeros(
                batch_size, sequence_length, device=input_seq.device, dtype=torch.bool
            )
        else:
            if write_key_mask.shape != input_seq.shape:
                raise ValueError("write_key_mask must have the same [B,T] shape as input_seq")
            write_key_mask = write_key_mask.to(device=input_seq.device, dtype=torch.bool)

        if closure_mask is None:
            effective_closure_mask = torch.ones(
                batch_size, sequence_length, device=input_seq.device, dtype=torch.bool
            )
        else:
            if closure_mask.shape != input_seq.shape:
                raise ValueError("closure_mask must have the same [B,T] shape as input_seq")
            effective_closure_mask = closure_mask.to(device=input_seq.device, dtype=torch.bool)

        teacher_logits = None
        if compute_closure:
            if not self.uses_rpsm:
                raise ValueError("predictive closure supervision is currently defined for RPSM")
            if teacher_prefix is None:
                if state.steps != 0:
                    raise ValueError(
                        "teacher_prefix is required for closure training on a streamed chunk"
                    )
                teacher_context = input_seq
                current_offset = 0
            else:
                if teacher_prefix.ndim != 2 or teacher_prefix.shape[0] != batch_size:
                    raise ValueError("teacher_prefix must have shape [B,T_prefix]")
                if teacher_prefix.shape[1] != state.steps:
                    raise ValueError(
                        "teacher_prefix length must equal the number of tokens already in memory_state"
                    )
                teacher_context = torch.cat([teacher_prefix.to(input_seq.device), input_seq], dim=1)
                current_offset = teacher_prefix.shape[1]
            # Teacher is deterministic and stop-gradient. It sees only the causal
            # prefix, never tokens after the prediction position.
            previous_mode = self.controller.training
            self.controller.eval()
            with torch.no_grad():
                full_teacher = self.controller.full_context_logits(teacher_context)
                teacher_logits = full_teacher[:, current_offset : current_offset + sequence_length]
            self.controller.train(previous_mode)

        read_vec = state.last_read
        if self.uses_predictive_memory:
            memory_signal = state.last_log_variance
        else:
            memory_signal = state.last_confidence

        logits_steps = []
        recon_steps = []
        closure_steps = []
        correction_steps = []
        if return_attn and self.uses_predictive_memory:
            predictive_variance_steps = []
            leverage_steps = []
            feature_steps = []
            innovation_nll_steps = []
            innovation_residual_steps = []
            write_weight_steps = []
        elif return_attn and self.uses_rpsm:
            read_weight_steps = []
            basis_conf_steps = []
            residual_conf_steps = []
            surprise_steps = []
            expansion_steps = []
            merge_steps = []
            residual_written_steps = []
            occupancy_steps = []
        elif return_attn:
            stm_weights_steps = []
            ltm_weights_steps = []
            write_weights_steps = []
            stm_conf_steps = []
            ltm_conf_steps = []
            stm_ambiguity_steps = []
            ltm_ambiguity_steps = []
            retrieval_confidence_steps = []

        beta_read = F.softplus(self.controller.beta_read).clamp(1.0, 30.0)
        for local_t in range(sequence_length):
            absolute_t = state.steps
            current_input = input_seq[:, local_t : local_t + 1]
            controller_state, read_key, write_key, write_value, write_gate = self.controller(
                current_input,
                read_vec,
                memory_signal,
                position_offset=absolute_t % self.cfg.model.max_seq_len,
            )

            if self.uses_predictive_memory:
                read_vec, memory_signal, state, read_diag = self.memory.read(state, read_key)
                logits = self.controller.predict(controller_state, read_vec, memory_signal)
                recon = self.hallucination_head(read_vec)
            elif self.uses_rpsm:
                read_vec, memory_signal, state, read_diag = self.memory.read(
                    state, read_key, beta_read
                )
                logits = self.controller.predict(controller_state, read_vec, memory_signal)
                recon = self.hallucination_head(read_vec)
            else:
                (
                    read_vec,
                    read_w_stm,
                    read_w_ltm,
                    conf_stm,
                    conf_ltm,
                    memory_signal,
                    state,
                ) = self.memory.read(state, read_key, beta_read)
                read_stm_ambiguity = (
                    read_w_stm.mean(dim=1) * state.stm.ambiguity
                ).sum(dim=-1, keepdim=True)
                read_ltm_ambiguity = (
                    read_w_ltm.mean(dim=1) * state.ltm.ambiguity
                ).sum(dim=-1, keepdim=True)
                logits = self.controller.predict(controller_state, read_vec, memory_signal)
                recon = self.hallucination_head(read_vec)

            # Student prediction is generated before the current token is written.
            closure_kl = None
            correction_expanded = torch.zeros(
                batch_size, device=input_seq.device, dtype=torch.float32
            )
            if teacher_logits is not None:
                teacher_probs = torch.softmax(teacher_logits[:, local_t].float(), dim=-1)
                student_log_probs = torch.log_softmax(logits.float(), dim=-1)
                closure_kl = F.kl_div(
                    student_log_probs, teacher_probs, reduction="none"
                ).sum(dim=-1)
                closure_steps.append(closure_kl)

            # Pair-aware binding: key tokens are buffered and the next committed
            # payload is associated with that key.
            capture_key = write_key_mask[:, local_t]
            pending_key = torch.where(
                capture_key[:, None, None], write_key, state.pending_key
            )
            pending_valid = state.pending_key_valid | capture_key
            effective_write_key = torch.where(
                pending_valid[:, None, None], pending_key, write_key
            )

            if self.uses_rpsm:
                # Recursive state update happens for every observed event, whether
                # or not the event is admitted to the explicit predictive basis.
                state, update_diag = self.memory.advance(state, controller_state)
                state, write_diag = self.memory.write(
                    state,
                    effective_write_key,
                    write_value,
                    write_gate=write_gate,
                    write_mask=write_mask[:, local_t],
                )

                # Counterexample-guided basis expansion. A query is a refinement
                # candidate only when it has a teacher disagreement, belongs to
                # the closure supervision mask and exceeds the configured KL gap.
                if (
                    teacher_logits is not None
                    and self.training
                    and self.cfg.memory.rpsm_counterexample_expansion
                ):
                    expand_mask = self.memory.counterexample_mask(
                        closure_kl,
                        effective_closure_mask[:, local_t],
                    )
                    correction = self.counterexample_projection(
                        (teacher_probs - torch.softmax(logits.detach().float(), dim=-1)).detach()
                    )
                    correction_values = correction.unsqueeze(1).expand(
                        -1, self.cfg.memory.heads, -1
                    )
                    state, counter_diag = self.memory.expand_from_counterexample(
                        state, read_key, correction_values, expand_mask
                    )
                    correction_expanded = counter_diag["expanded"].sum(dim=-1)
                state = RPSMState(
                    **{
                        name: getattr(state, name)
                        for name in state.__dataclass_fields__
                        if name not in {"pending_key", "pending_key_valid"}
                    },
                    pending_key=pending_key,
                    pending_key_valid=pending_valid & ~write_mask[:, local_t],
                )
                read_vec = state.last_read
                memory_signal = state.last_confidence
            elif self.uses_predictive_memory:
                state, write_diag = self.memory.write(
                    state,
                    effective_write_key,
                    write_value,
                    write_mask=write_mask[:, local_t],
                )
                state = PredictiveMemoryState(
                    covariance=state.covariance,
                    mean=state.mean,
                    shape=state.shape,
                    scale=state.scale,
                    observations=state.observations,
                    last_read=state.last_read,
                    last_log_variance=state.last_log_variance,
                    pending_key=pending_key,
                    pending_key_valid=pending_valid & ~write_mask[:, local_t],
                    steps=state.steps,
                )
                state = self.memory.step_complete(state)
                read_vec = state.last_read
                memory_signal = state.last_log_variance
            else:
                effective_write_gate = write_gate.mean(dim=-1)
                state, write_weights = self.memory.write(
                    state,
                    effective_write_key,
                    write_value,
                    effective_write_gate,
                    write_mask=write_mask[:, local_t],
                )
                state = MOSAICState(
                    stm=state.stm,
                    ltm=state.ltm,
                    last_read=state.last_read,
                    last_confidence=state.last_confidence,
                    pending_key=pending_key,
                    pending_key_valid=pending_valid & ~write_mask[:, local_t],
                    steps=state.steps,
                )
                state = self.memory.step_complete(state)
                read_vec = state.last_read
                memory_signal = state.last_confidence

            logits_steps.append(logits.unsqueeze(1))
            recon_steps.append(recon.unsqueeze(1))
            correction_steps.append(correction_expanded.unsqueeze(1))

            if return_attn and self.uses_predictive_memory:
                predictive_variance_steps.append(read_diag["predictive_variance"].unsqueeze(1))
                leverage_steps.append(read_diag["posterior_leverage"].unsqueeze(1))
                feature_steps.append(read_diag["features"].unsqueeze(1))
                innovation_nll_steps.append(write_diag["innovation_nll"].unsqueeze(1))
                innovation_residual_steps.append(write_diag["innovation_residual"].unsqueeze(1))
                write_weight_steps.append(write_diag["write_weight"].unsqueeze(1))
            elif return_attn and self.uses_rpsm:
                read_weight_steps.append(read_diag["read_weights"].unsqueeze(1))
                basis_conf_steps.append(read_diag["basis_confidence"].unsqueeze(1))
                residual_conf_steps.append(read_diag["residual_confidence"].unsqueeze(1))
                surprise_steps.append(update_diag["surprise"].unsqueeze(1))
                expansion_steps.append(write_diag["expanded"].mean(dim=-1).unsqueeze(1))
                merge_steps.append(write_diag["merged"].mean(dim=-1).unsqueeze(1))
                residual_written_steps.append(update_diag["residual_written"].unsqueeze(1))
                occupancy_steps.append(write_diag["basis_occupancy"].unsqueeze(1))
            elif return_attn:
                stm_weights_steps.append(read_w_stm.unsqueeze(1))
                ltm_weights_steps.append(read_w_ltm.unsqueeze(1))
                write_weights_steps.append(write_weights.unsqueeze(1))
                stm_conf_steps.append(conf_stm.unsqueeze(1))
                ltm_conf_steps.append(conf_ltm.unsqueeze(1))
                stm_ambiguity_steps.append(read_stm_ambiguity.unsqueeze(1))
                ltm_ambiguity_steps.append(read_ltm_ambiguity.unsqueeze(1))
                retrieval_confidence_steps.append(memory_signal.unsqueeze(1))

        logits = torch.cat(logits_steps, dim=1)
        reconstruction = torch.cat(recon_steps, dim=1)
        auxiliary = None
        if return_attn and self.uses_predictive_memory:
            auxiliary = {
                "predictive_variance": torch.cat(predictive_variance_steps, dim=1),
                "posterior_leverage": torch.cat(leverage_steps, dim=1),
                "memory_features": torch.cat(feature_steps, dim=1),
                "innovation_nll": torch.cat(innovation_nll_steps, dim=1),
                "innovation_residual": torch.cat(innovation_residual_steps, dim=1),
                "write_weight": torch.cat(write_weight_steps, dim=1),
            }
        elif return_attn and self.uses_rpsm:
            basis_rate = state.basis_active.float().mean()
            residual_rate = state.residual_active.float().mean() if self.memory.residual_slots else basis_rate.new_zeros(())
            auxiliary = {
                "read_weights": torch.cat(read_weight_steps, dim=1),
                "basis_confidence": torch.cat(basis_conf_steps, dim=1),
                "residual_confidence": torch.cat(residual_conf_steps, dim=1),
                "surprise": torch.cat(surprise_steps, dim=1),
                "basis_expansion": torch.cat(expansion_steps, dim=1),
                "basis_merge": torch.cat(merge_steps, dim=1),
                "residual_written": torch.cat(residual_written_steps, dim=1),
                "basis_occupancy": torch.cat(occupancy_steps, dim=1),
                "basis_rate_loss": basis_rate,
                "residual_rate": residual_rate,
                "counterexample_expansions": torch.cat(correction_steps, dim=1),
            }
        elif return_attn:
            auxiliary = {
                "read_weights_stm": torch.cat(stm_weights_steps, dim=1),
                "read_weights_ltm": torch.cat(ltm_weights_steps, dim=1),
                "write_weights_stm": torch.cat(write_weights_steps, dim=1),
                "confidence_stm": torch.cat(stm_conf_steps, dim=1),
                "confidence_ltm": torch.cat(ltm_conf_steps, dim=1),
                "ambiguity_stm": torch.cat(stm_ambiguity_steps, dim=1),
                "ambiguity_ltm": torch.cat(ltm_ambiguity_steps, dim=1),
                "retrieval_confidence": torch.cat(retrieval_confidence_steps, dim=1),
            }

        if teacher_logits is not None:
            closure_tensor = torch.stack(closure_steps, dim=1)
            active = effective_closure_mask.to(closure_tensor.dtype)
            closure_loss = (closure_tensor * active).sum() / active.sum().clamp_min(1.0)
            if auxiliary is None:
                auxiliary = {}
            auxiliary["closure_loss"] = closure_loss
            auxiliary["closure_kl_per_token"] = closure_tensor
            auxiliary["teacher_logits"] = teacher_logits
        if return_state:
            return logits, reconstruction, auxiliary, state
        return logits, reconstruction, auxiliary
