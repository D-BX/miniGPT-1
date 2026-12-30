import torch
import torch.nn as nn


class GPTEmbedding(nn.Module):
    """Combine learned token and positional embeddings."""

    def __init__(self, vocab_size, embedding_dim, context_length):
        super().__init__()

        self.context_length = context_length

        # Each vocabulary entry gets its own trainable vector.
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Each possible sequence position gets a trainable vector.
        self.position_embedding = nn.Embedding(
            context_length,
            embedding_dim
        )

    def forward(self, token_ids):
        # Input shape: (batch_size, num_tokens)
        _, num_tokens = token_ids.shape

        if num_tokens > self.context_length:
            raise ValueError("Input exceeds maximum context length")

        # Shape: (batch_size, num_tokens, embedding_dim)
        token_embeddings = self.token_embedding(token_ids)

        # Generate position indices on the same device as the input.
        positions = torch.arange(
            num_tokens,
            device=token_ids.device
        )

        # Shape: (num_tokens, embedding_dim)
        position_embeddings = self.position_embedding(positions)

        # Broadcasting applies the same positional vectors
        # across every sequence in the batch.
        return token_embeddings + position_embeddings

    def forward_cached(self, token_ids, position_offset=0):

        num_tokens = token_ids.shape[1]

        end_position = position_offset + num_tokens

        if end_position > self.position_embedding.num_embeddings:
            raise ValueError("Context length exceeded")

        positions = torch.arange(
            position_offset,
            end_position,
            device=token_ids.device
        )

        return (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
        )
