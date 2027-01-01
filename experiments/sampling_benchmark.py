import torch

from minigpt.checkpoint import load_checkpoint
from minigpt.generation import generate, generate_sampled


device = "cpu"

model, tokenizer = load_checkpoint(
    "checkpoints/minigpt_4layers_full.pt",
    device=device
)

prompt = "My lord,"

tokens = torch.tensor(
    [tokenizer.encode(prompt)],
    dtype=torch.long,
    device=device
)

print("--- Greedy decoding ---")

output = generate(model, tokens, 100)

print(tokenizer.decode(output[0].tolist()))

for temperature in [0.5, 0.8, 1.0, 1.5]:

    torch.manual_seed(42)

    output = generate_sampled(
        model,
        tokens,
        max_new_tokens=100,
        temperature=temperature,
        top_k=20
    )

    print(f"\n--- Temperature: {temperature} ---")
    print(tokenizer.decode(output[0].tolist()))
