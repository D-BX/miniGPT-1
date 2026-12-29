import torch

from minigpt.transformer import TransformerBlock


def test_transformer_shape():
    block = TransformerBlock(128, 128, 4)

    x = torch.randn(8, 16, 128)

    assert block(x).shape == x.shape


def test_transformer_parameters():
    block = TransformerBlock(128, 128, 4)

    parameters = sum(
        p.numel() for p in block.parameters()
    )

    assert parameters == 197760


def test_transformer_causal_independence():
    block = TransformerBlock(128, 128, 4)
    block.eval()

    x = torch.randn(1, 6, 128)
    modified = x.clone()

    modified[:, 3:] = torch.randn(1, 3, 128)

    torch.testing.assert_close(
        block(x)[:, :3],
        block(modified)[:, :3]
    )


def test_transformer_residual():
    block = TransformerBlock(128, 128, 4)
    block.eval()

    # Disable the transformations to verify that
    # the residual paths preserve the original input.
    with torch.no_grad():
        for param in block.attention.parameters():
            param.zero_()

        for param in block.feedforward.parameters():
            param.zero_()

    x = torch.randn(2, 6, 128)

    torch.testing.assert_close(block(x), x)


def test_transformer_gradients():
    block = TransformerBlock(128, 128, 4)

    x = torch.randn(2, 6, 128)

    block(x).square().mean().backward()

    for param in block.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
