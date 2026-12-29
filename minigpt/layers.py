import math

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Normalize each token across its embedding dimensions."""

    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()

        self.eps = eps

        # Learnable parameters allow the model to control
        # the scale and shift after normalization.
        self.scale = nn.Parameter(torch.ones(embedding_dim))
        self.shift = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x):
        # Calculate statistics independently for each token.
        mean = x.mean(dim=-1, keepdim=True)

        variance = x.var(
            dim=-1,
            keepdim=True,
            unbiased=False
        )

        # Normalize to approximately zero mean and unit variance.
        normalized = (x - mean) / torch.sqrt(
            variance + self.eps
        )

        return self.scale * normalized + self.shift

class GELU(nn.Module):
    """Gaussian Error Linear Unit activation."""

    def forward(self, x):
        # Efficient approximation of the Gaussian CDF.
        return 0.5 * x * (
            1 + torch.tanh(
                math.sqrt(2 / math.pi)
                * (x + 0.044715 * x.pow(3))
            )
        )

class FeedForward(nn.Module):
    """Position-wise nonlinear feature transformation."""

    def __init__(self, embedding_dim, expansion_factor=4):
        super().__init__()

        hidden_dim = embedding_dim * expansion_factor

        self.layers = nn.Sequential(
            # Expand into a higher-dimensional feature space.
            nn.Linear(embedding_dim, hidden_dim),

            # Introduce nonlinearity.
            GELU(),

            # Project back to the original embedding dimension.
            nn.Linear(hidden_dim, embedding_dim)
        )

    def forward(self, x):
        return self.layers(x)
