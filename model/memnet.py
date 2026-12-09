"""MOSAIC-MemNet: Transformer controller with self-verifying associative memory."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .associative_memory import MOSAICMemory, MOSAICState
from .controller import TransformerController


class MemNet(nn.Module):
    """Memory-augmented sequence model.

    Memory is local to a sequence by default. Pass ``memory_state`` returned by a
    previous call to continue a stream across chunks. Set ``detach()`` on that
    state between chunks for truncated backpropagation through time.

    Return contract remains ``(logits, reconstruction, auxiliary)``. When
    ``return_attn=True``, auxiliary is a dict of retrieval/write diagnostics.
    When ``return_state=True``, a fourth return item contains the updated state.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.memory = MOSAICMemory(cfg)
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

    def forward(
        self,
        input_seq: torch.Tensor,
        return_attn: bool = False,
        memory_state: Optional[MOSAICState] = None,
        write_mask: Optional[torch.Tensor] = None,
        write_key_mask: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ):
        if input_seq.ndim != 2:
            raise ValueError("input_seq must have shape [batch, sequence]")
        batch_size, sequence_length = input_seq.shape
        if sequence_length == 0:
            raise ValueError("input_seq must contain at least one token")

        if memory_state is None:
            memory_state = self.memory.initial_state(
                batch_size=batch_size,
                device=input_seq.device,
                dtype=self.controller.embed.weight.dtype,
            )
        elif memory_state.last_read.shape[0] != batch_size:
            raise ValueError("memory_state batch size does not match input_seq")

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

        read_vec = memory_state.last_read
        read_confidence = memory_state.last_confidence
        state = memory_state
        logits_steps = []
        recon_steps = []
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
                current_input, read_vec, read_confidence,
                position_offset=absolute_t % self.cfg.model.max_seq_len,
            )

            (
                read_vec,
                read_w_stm,
                read_w_ltm,
                conf_stm,
                conf_ltm,
                read_confidence,
                state,
            ) = self.memory.read(state, read_key, beta_read)

            # Snapshot pre-write ambiguity: diagnostics must describe the slots
            # that actually produced this read, not post-write/post-consolidation state.
            read_stm_ambiguity = (
                read_w_stm.mean(dim=1) * state.stm.ambiguity
            ).sum(dim=-1, keepdim=True)
            read_ltm_ambiguity = (
                read_w_ltm.mean(dim=1) * state.ltm.ambiguity
            ).sum(dim=-1, keepdim=True)

            # Current-token logits see both the retrieved content and its
            # calibrated reliability; the confidence is not lost to LayerNorm.
            logits = self.controller.predict(controller_state, read_vec, read_confidence)
            recon = self.hallucination_head(read_vec)

            # Pair-aware binding: a preceding key token can be buffered and bound
            # to the payload emitted at the current value token.
            capture_key = write_key_mask[:, local_t]
            pending_key = torch.where(
                capture_key[:, None, None], write_key, state.pending_key
            )
            pending_valid = state.pending_key_valid | capture_key
            effective_write_key = torch.where(
                pending_valid[:, None, None], pending_key, write_key
            )
            effective_write_gate = write_gate.mean(dim=-1)
            state, write_weights = self.memory.write(
                state,
                effective_write_key,
                write_value,
                effective_write_gate,
                write_mask=write_mask[:, local_t],
            )
            committed = write_mask[:, local_t]
            state = type(state)(
                stm=state.stm,
                ltm=state.ltm,
                last_read=state.last_read,
                last_confidence=state.last_confidence,
                pending_key=pending_key,
                pending_key_valid=pending_valid & ~committed,
                steps=state.steps,
            )
            state = self.memory.step_complete(state)
            read_vec = state.last_read
            read_confidence = state.last_confidence

            logits_steps.append(logits.unsqueeze(1))
            recon_steps.append(recon.unsqueeze(1))
            if return_attn:
                stm_weights_steps.append(read_w_stm.unsqueeze(1))
                ltm_weights_steps.append(read_w_ltm.unsqueeze(1))
                write_weights_steps.append(write_weights.unsqueeze(1))
                stm_conf_steps.append(conf_stm.unsqueeze(1))
                ltm_conf_steps.append(conf_ltm.unsqueeze(1))
                stm_ambiguity_steps.append(read_stm_ambiguity.unsqueeze(1))
                ltm_ambiguity_steps.append(read_ltm_ambiguity.unsqueeze(1))
                retrieval_confidence_steps.append(read_confidence.unsqueeze(1))

        logits = torch.cat(logits_steps, dim=1)
        reconstruction = torch.cat(recon_steps, dim=1)
        auxiliary = None
        if return_attn:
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

        if return_state:
            return logits, reconstruction, auxiliary, state
        return logits, reconstruction, auxiliary
