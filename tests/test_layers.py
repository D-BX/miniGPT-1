import torch
import torch.nn.functional as F

from minigpt.layers import LayerNorm, GELU, FeedForward


def test_layer_norm_mean():
    layer = LayerNorm(128)
    x = torch.randn(8, 16, 128)

    output = layer(x)

    torch.testing.assert_close(
        output.mean(dim=-1),
        torch.zeros(8, 16),
        atol=1e-6,
        rtol=0
    )


def test_layer_norm_variance():
    layer = LayerNorm(128)
    x = torch.randn(8, 16, 128)

    output = layer(x)

    torch.testing.assert_close(
        output.var(dim=-1, unbiased=False),
        torch.ones(8, 16),
        atol=1e-4,
        rtol=0
    )


def test_layer_norm_reference():
    layer = LayerNorm(128)
    x = torch.randn(2, 6, 128)

    expected = F.layer_norm(x, (128,))

    torch.testing.assert_close(layer(x), expected)


def test_gelu_reference():
    x = torch.linspace(-5, 5, 100)

    expected = F.gelu(x, approximate="tanh")

    torch.testing.assert_close(GELU()(x), expected)


def test_feedforward_shape():
    layer = FeedForward(128)
    x = torch.randn(8, 16, 128)

    assert layer(x).shape == x.shape


def test_feedforward_gradients():
    layer = FeedForward(128)
    x = torch.randn(2, 6, 128)

    layer(x).square().mean().backward()

    for param in layer.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
