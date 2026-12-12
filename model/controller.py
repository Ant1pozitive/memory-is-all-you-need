"""Transformer controller shared by RPSM, PPM and MOSAIC memory backends."""

import torch
import torch.nn as nn


class TransformerController(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        mem_dim: int,
        n_heads: int,
        num_layers: int,
        num_heads_attn: int,
        max_seq_len: int,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads_attn != 0:
            raise ValueError("embed_dim must be divisible by num_heads_attn")

        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.empty(1, max_seq_len, embed_dim))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.mem_proj = nn.Linear(mem_dim + 1, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads_attn,
            dim_feedforward=hidden_dim,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

        # A shared memory address keeps the content component consistent between
        # write and query. A small context residual still allows disambiguation.
        self.to_memory_content = nn.Linear(embed_dim, n_heads * mem_dim, bias=False)
        self.to_memory_context = nn.Linear(embed_dim, n_heads * mem_dim, bias=False)
        self.context_key_gate = nn.Parameter(torch.full((n_heads,), -2.0))
        self.to_write_val = nn.Linear(embed_dim, n_heads * mem_dim)
        self.to_add = nn.Linear(embed_dim, n_heads)
        self.output_head = nn.Linear(embed_dim + mem_dim + 1, vocab_size)

        self.beta_read = nn.Parameter(torch.ones(n_heads))
        self.n_heads = n_heads
        self.mem_dim = mem_dim
        self.max_seq_len = max_seq_len

    def forward(
        self,
        input_seq: torch.Tensor,
        previous_read: torch.Tensor,
        previous_memory_signal: torch.Tensor,
        position_offset: int = 0,
    ):
        """Encode current input and emit memory addressing/write parameters.

        The caller performs memory retrieval after this method and then invokes
        ``predict``. This avoids the one-token retrieval lag in the old controller.
        """
        if input_seq.ndim != 2:
            raise ValueError("input_seq must have shape [batch, sequence]")
        batch_size, seq_len = input_seq.shape
        end_position = position_offset + seq_len
        if position_offset < 0 or end_position > self.max_seq_len:
            raise ValueError(
                f"position range [{position_offset}, {end_position}) exceeds "
                f"max_seq_len={self.max_seq_len}"
            )

        content_embeddings = self.embed(input_seq)
        token_embeddings = content_embeddings
        positions = self.pos_emb[:, position_offset:end_position, :].to(token_embeddings.dtype)
        token_embeddings = token_embeddings + positions
        # The scalar is architecture-specific: calibrated confidence for MOSAIC,
        # log posterior-predictive variance for Bayesian predictive memory.
        memory_input = torch.cat(
            [previous_read, previous_memory_signal.reshape(batch_size, 1)], dim=-1
        )
        memory_token = self.mem_proj(memory_input).unsqueeze(1)
        sequence_with_memory = torch.cat([token_embeddings, memory_token], dim=1)
        encoded = self.transformer(sequence_with_memory)
        controller_state = encoded[:, -1]

        content_key = self.to_memory_content(content_embeddings.mean(dim=1)).view(
            batch_size, self.n_heads, self.mem_dim
        )
        context_key = self.to_memory_context(controller_state).view(
            batch_size, self.n_heads, self.mem_dim
        )
        context_gate = torch.sigmoid(self.context_key_gate).view(1, self.n_heads, 1)
        memory_key = content_key + context_gate * context_key
        read_key = memory_key
        write_key = memory_key
        write_value = self.to_write_val(controller_state).view(
            batch_size, self.n_heads, self.mem_dim
        )
        write_gate = torch.sigmoid(self.to_add(controller_state))
        return controller_state, read_key, write_key, write_value, write_gate

    def full_context_logits(
        self, input_seq: torch.Tensor, position_offset: int = 0
    ) -> torch.Tensor:
        """Causal full-context teacher logits for closure distillation.

        The teacher sees every token in the supplied context prefix, but the
        upper-triangular mask prevents access to future tokens.  It deliberately
        receives a zero external-memory read: this is the full-context reference
        that the compressed recurrent state is trained to approximate.
        """
        if input_seq.ndim != 2 or input_seq.shape[1] < 1:
            raise ValueError("input_seq must have shape [B,T] with T >= 1")
        batch_size, seq_len = input_seq.shape
        end_position = position_offset + seq_len
        if position_offset < 0 or end_position > self.max_seq_len:
            raise ValueError(
                f"teacher position range [{position_offset}, {end_position}) "
                f"exceeds max_seq_len={self.max_seq_len}"
            )
        token_embeddings = self.embed(input_seq)
        positions = self.pos_emb[:, position_offset:end_position, :].to(
            token_embeddings.dtype
        )
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=input_seq.device, dtype=torch.bool),
            diagonal=1,
        )
        states = self.transformer(token_embeddings + positions, mask=causal_mask)
        zero_read = states.new_zeros(batch_size, seq_len, self.mem_dim)
        zero_signal = states.new_zeros(batch_size, seq_len)
        return self.predict(states, zero_read, zero_signal)

    def predict(
        self,
        controller_state: torch.Tensor,
        read_vec: torch.Tensor,
        memory_signal: torch.Tensor,
    ) -> torch.Tensor:
        signal_feature = memory_signal
        if signal_feature.ndim == controller_state.ndim - 1:
            signal_feature = signal_feature.unsqueeze(-1)
        return self.output_head(
            torch.cat([controller_state, read_vec, signal_feature], dim=-1)
        )
