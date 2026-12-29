import torch
import time

from pathlib import Path
from minigpt.tokenizer import BPETokenizer
from minigpt.dataset import create_dataloader
from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.training import calculate_loss, train_step


torch.manual_seed(42)

device = torch.device("mps")

text = Path("data/shakespeare.txt").read_text()

tokenizer = BPETokenizer()
tokenizer.train(text[:50000], 512)

token_ids = tokenizer.encode(text[:60000])

loader = create_dataloader(
    token_ids,
    context_length=128,
    stride=64,
    batch_size=8
)

model = GPTModel(
    GPTConfig(vocab_size=tokenizer.vocab_size)
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0004,
    weight_decay=0.1
)

# Deliberately reuse the same batch to test
# whether the model is capable of learning.
inputs, targets = next(iter(loader))

inputs = inputs.to(device)
targets = targets.to(device)

model.eval()

with torch.no_grad():
    initial_loss = calculate_loss(
        model, inputs, targets
    ).item()

print(f"Initial loss: {initial_loss:.4f}")

start = time.perf_counter()

for step in range(1, 201):

    loss = train_step(
        model, inputs, targets, optimizer
    )

    if step % 20 == 0:
        print(f"Step {step:3d} | Loss: {loss:.4f}")

torch.mps.synchronize()

elapsed = time.perf_counter() - start

model.eval()

with torch.no_grad():
    final_loss = calculate_loss(
        model, inputs, targets
    ).item()

print(f"\nFinal loss: {final_loss:.4f}")
print(f"Training time: {elapsed:.2f}s")
print(f"Tokens/sec: {200 * inputs.numel() / elapsed:.2f}")
