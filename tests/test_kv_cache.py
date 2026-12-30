import torch

from minigpt.attention import MultiHeadAttention
from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.generation import generate, generate_cached


def test_cached_attention_equivalence():

    torch.manual_seed(42)

    attention = MultiHeadAttention(128, 128, 4)
    attention.eval()

    x = torch.randn(1, 16, 128)

    with torch.no_grad():

        # Reference: process the entire sequence.
        expected = attention(x)

        cache = None
        outputs = []

        # Process one token at a time.
        for i in range(x.shape[1]):

            output, cache = attention.forward_cached(
                x[:, i:i + 1],
                past_kv=cache
            )

            outputs.append(output)

        actual = torch.cat(outputs, dim=1)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-4
    )

    keys, values = cache

    assert keys.shape == (1, 4, 16, 32)
    assert values.shape == (1, 4, 16, 32)


def test_cached_model_equivalence():

    torch.manual_seed(42)

    model = GPTModel(GPTConfig())
    model.eval()

    tokens = torch.randint(0, 512, (1, 32))

    with torch.no_grad():

        expected = model(tokens)

        cache = None
        outputs = []

        for i in range(tokens.shape[1]):

            logits, cache = model.forward_cached(
                tokens[:, i:i + 1],
                past_kv=cache
            )

            outputs.append(logits)

        actual = torch.cat(outputs, dim=1)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-4
    )

    assert len(cache) == 4

    for keys, values in cache:
        assert keys.shape == (1, 4, 32, 32)
        assert values.shape == (1, 4, 32, 32)


def test_cached_generation_equivalence():

    torch.manual_seed(42)

    model = GPTModel(GPTConfig())
    model.eval()

    prompt = torch.randint(0, 512, (1, 16))

    expected = generate(model, prompt, 20)
    actual = generate_cached(model, prompt, 20)

    assert torch.equal(actual, expected)


def test_cached_generation_context_overflow():

    torch.manual_seed(42)

    config = GPTConfig(context_length=16)

    model = GPTModel(config)
    model.eval()

    prompt = torch.randint(0, 512, (1, 13))

    # Force generation beyond the context window.
    expected = generate(model, prompt, 10)
    actual = generate_cached(model, prompt, 10)

    assert torch.equal(actual, expected)