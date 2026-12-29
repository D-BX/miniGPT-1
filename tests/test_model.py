import torch

from minigpt.config import GPTConfig
from minigpt.model import GPTModel


def test_model_output_shape():
    config = GPTConfig()
    model = GPTModel(config)

    tokens = torch.randint(0, config.vocab_size, (2, 128))
    logits = model(tokens)

    assert logits.shape == (2, 128, 512)


def test_model_parameter_count():
    model = GPTModel(GPTConfig())

    count = sum(p.numel() for p in model.parameters())

    assert count == 938752


def test_variable_sequence_length():
    model = GPTModel(GPTConfig())

    tokens = torch.randint(0, 512, (2, 16))

    assert model(tokens).shape == (2, 16, 512)


def test_model_causality():
    model = GPTModel(GPTConfig())
    model.eval()

    tokens = torch.randint(0, 512, (1, 16))
    modified = tokens.clone()

    # Change only future tokens.
    modified[:, 8:] = (modified[:, 8:] + 1) % 512

    with torch.no_grad():
        original_output = model(tokens)
        modified_output = model(modified)

    # Earlier predictions must not depend on future tokens.
    torch.testing.assert_close(
        original_output[:, :8],
        modified_output[:, :8]
    )


def test_model_gradient_flow():
    model = GPTModel(GPTConfig())

    tokens = torch.randint(0, 512, (2, 16))
    logits = model(tokens)

    loss = logits.square().mean()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
