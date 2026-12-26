import math

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """Single-head scaled dot-product causal self-attention."""

    def __init__(self, embedding_dim, context_length):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.context_length = context_length

        # Separate learned projections for matching
        # tokens and retrieving their information.
        self.W_query = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

        self.W_key = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

        self.W_value = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

        # True identifies future positions that must be masked.
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(
                    context_length,
                    context_length,
                    dtype=torch.bool
                ),
                diagonal=1
            )
        )

    def forward(self, x, return_weights=False):
        # x: (batch_size, num_tokens, embedding_dim)
        _, num_tokens, _ = x.shape

        if num_tokens > self.context_length:
            raise ValueError("Input exceeds maximum context length")

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # Compare every query against every key.
        # Shape: (batch_size, num_tokens, num_tokens)
        scores = queries @ keys.transpose(-2, -1)

        # Prevent large dot products from saturating softmax.
        scores = scores / math.sqrt(self.embedding_dim)

        # Block access to future tokens.
        mask = self.mask[:num_tokens, :num_tokens]

        scores = scores.masked_fill(
            mask, float("-inf")
        )

        # Normalize each query's attention distribution.
        weights = torch.softmax(scores, dim=-1)

        # Combine the value vectors using attention weights.
        # Shape: (batch_size, num_tokens, embedding_dim)
        output = weights @ values

        if return_weights:
            return output, weights

        return output
