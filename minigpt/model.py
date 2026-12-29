import torch.nn as nn

from minigpt.config import GPTConfig
from minigpt.embeddings import GPTEmbedding
from minigpt.transformer import TransformerBlock
from minigpt.layers import LayerNorm


class GPTModel(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.config = config

        self.embedding = GPTEmbedding(
            config.vocab_size,
            config.embedding_dim,
            config.context_length
        )

        self.embedding_dropout = nn.Dropout(config.dropout)

        # Each transformer block has independent parameters.
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim=config.embedding_dim,
                    context_length=config.context_length,
                    num_heads=config.num_heads,
                    expansion_factor=config.expansion_factor,
                    dropout=config.dropout
                )
                for _ in range(config.num_layers)
            ]
        )

        self.final_norm = LayerNorm(config.embedding_dim)

        # Project each contextual representation into
        # scores for every token in the vocabulary.
        self.out_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

    def forward(self, token_ids):

        # (B, T) -> (B, T, D)
        x = self.embedding(token_ids)
        x = self.embedding_dropout(x)

        # Progressively refine contextual representations.
        x = self.blocks(x)

        x = self.final_norm(x)

        # (B, T, D) -> (B, T, V)
        logits = self.out_head(x)

        return logits
