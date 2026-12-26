import pytest
import torch

from minigpt.attention import CausalSelfAttention


def test_attention_shape():
    attention = CausalSelfAttention(128, 128)

    x = torch.randn(8, 16, 128)
    output = attention(x)

    assert output.shape == (8, 16, 128)


def test_attention_weights_sum():
    attention = CausalSelfAttention(128, 128)

    x = torch.randn(2, 6, 128)
    output, weights = attention(x, return_weights=True)

    assert weights.shape == (2, 6, 6)

    # Every query distributes 100% of its attention.
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(2, 6)
    )


def test_future_tokens_masked():
    attention = CausalSelfAttention(128, 128)

    x = torch.randn(2, 6, 128)
    _, weights = attention(x, return_weights=True)

    # Everything above the diagonal must be zero.
    future_weights = torch.triu(weights, diagonal=1)

    assert torch.count_nonzero(future_weights) == 0


def test_causal_independence():
    attention = CausalSelfAttention(128, 128)

    x = torch.randn(1, 6, 128)
    modified = x.clone()

    # Change the final three tokens.
    modified[:, 3:] = torch.randn(1, 3, 128)

    output1 = attention(x)
    output2 = attention(modified)

    # Earlier tokens must not be influenced by future tokens.
    torch.testing.assert_close(
        output1[:, :3],
        output2[:, :3]
    )


def test_attention_gradients():
    attention = CausalSelfAttention(128, 128)

    x = torch.randn(2, 6, 128)
    output = attention(x)

    output.square().mean().backward()

    for param in attention.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_attention_context_limit():
    attention = CausalSelfAttention(128, 128)

    x = torch.randn(1, 129, 128)

    with pytest.raises(ValueError):
        attention(x)
