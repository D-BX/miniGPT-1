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


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product causal self-attention."""

    def __init__(
        self,
        embedding_dim,
        context_length,
        num_heads=4
    ):
        super().__init__()

        if num_heads <= 0 or embedding_dim % num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by num_heads"
            )

        self.embedding_dim = embedding_dim
        self.context_length = context_length
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Project the full embedding into queries, keys and values.
        # Each projection contains the features for all heads.
        self.W_query = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

        self.W_key = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

        self.W_value = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

        # Learn how to combine information from different heads.
        self.out_proj = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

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
        batch_size, num_tokens, _ = x.shape

        if num_tokens > self.context_length:
            raise ValueError(
                "Input exceeds maximum context length"
            )

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # Separate projected features into individual heads.
        # Shape: (batch_size, num_tokens, num_heads, head_dim)
        queries = queries.reshape(
            batch_size, num_tokens, self.num_heads, self.head_dim
        )

        keys = keys.reshape(
            batch_size, num_tokens, self.num_heads, self.head_dim
        )

        values = values.reshape(
            batch_size, num_tokens, self.num_heads, self.head_dim
        )

        # Move the head dimension before the token dimension
        # so attention operates independently within each head.
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # Shape: (batch_size, num_heads, num_tokens, num_tokens)
        scores = queries @ keys.transpose(-2, -1)

        # Scale using the dimension of each individual head.
        scores = scores / math.sqrt(self.head_dim)

        # Broadcast the causal mask across batches and heads.
        mask = self.mask[:num_tokens, :num_tokens]

        scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)

        # Shape: (batch_size, num_heads, num_tokens, head_dim)
        context = weights @ values

        # Restore token-first ordering and concatenate all heads.
        context = context.transpose(1, 2).reshape(
            batch_size, num_tokens, self.embedding_dim
        )

        output = self.out_proj(context)

        if return_weights:
            return output, weights

        return output
