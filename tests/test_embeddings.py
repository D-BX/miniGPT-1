import pytest
import torch

from minigpt.embeddings import GPTEmbedding


def test_embedding_shape():
    layer = GPTEmbedding(512, 128, 128)

    token_ids = torch.randint(0, 512, (8, 128))
    output = layer(token_ids)

    assert output.shape == (8, 128, 128)


def test_embedding_parameter_count():
    layer = GPTEmbedding(512, 128, 128)

    parameters = sum(
        p.numel()
        for p in layer.parameters()
    )

    assert parameters == 81920


def test_position_embedding():
    layer = GPTEmbedding(512, 128, 128)

    # Same token at three different positions.
    token_ids = torch.tensor([[257, 257, 257]])

    output = layer(token_ids)

    # Verify that repeated tokens receive position-specific vectors.
    assert torch.allclose(
        output[0, 1] - output[0, 0],
        layer.position_embedding.weight[1]
        - layer.position_embedding.weight[0],
        atol=1e-6
    )


def test_context_length_limit():
    layer = GPTEmbedding(512, 128, 128)

    token_ids = torch.zeros(
        (1, 129), dtype=torch.long
    )

    with pytest.raises(ValueError):
        layer(token_ids)


def test_embedding_gradients():
    layer = GPTEmbedding(512, 128, 128)

    token_ids = torch.tensor([[10, 20, 30]])

    output = layer(token_ids)

    # Artificial loss to verify that gradients can propagate.
    output.sum().backward()

    assert layer.token_embedding.weight.grad is not None
    assert layer.position_embedding.weight.grad is not None
