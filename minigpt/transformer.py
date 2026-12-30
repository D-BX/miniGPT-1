import torch.nn as nn

from minigpt.attention import MultiHeadAttention
from minigpt.layers import LayerNorm, FeedForward


class TransformerBlock(nn.Module):
    """A pre-normalization GPT-style transformer block."""

    def __init__(
        self,
        embedding_dim,
        context_length,
        num_heads=4,
        expansion_factor=4,
        dropout=0.1
    ):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim,
            context_length,
            num_heads
        )

        self.feedforward = FeedForward(
            embedding_dim,
            expansion_factor
        )

        # Separate normalization layers for each sublayer.
        self.norm1 = LayerNorm(embedding_dim)
        self.norm2 = LayerNorm(embedding_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # Attention sublayer with residual connection.
        shortcut = x

        x = self.norm1(x)
        x = self.attention(x)
        x = self.dropout(x)

        x = x + shortcut

        # Feedforward sublayer with residual connection.
        shortcut = x

        x = self.norm2(x)
        x = self.feedforward(x)
        x = self.dropout(x)

        x = x + shortcut

        return x

    def forward_cached(self, x, past_kv=None):

        shortcut = x

        x = self.norm1(x)

        x, updated_kv = self.attention.forward_cached(
            x,
            past_kv=past_kv
        )

        x = self.dropout(x)
        x = x + shortcut

        shortcut = x

        x = self.norm2(x)
        x = self.feedforward(x)
        x = self.dropout(x)

        x = x + shortcut

        return x, updated_kv
