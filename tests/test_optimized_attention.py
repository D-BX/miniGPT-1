import torch

from minigpt.attention import MultiHeadAttention


def test_sdpa_equivalence():

    torch.manual_seed(42)

    attention = MultiHeadAttention(128, 128, 4)
    attention.eval()

    x = torch.randn(2, 64, 128)

    with torch.no_grad():

        attention.use_sdpa = False
        expected = attention(x)

        attention.use_sdpa = True
        actual = attention(x)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-4
    )
