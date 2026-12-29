import math
import time
import torch
import argparse

from pathlib import Path

from minigpt.tokenizer import BPETokenizer
from minigpt.dataset import create_dataloader
from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.training import train_step, evaluate_loss
from minigpt.generation import generate


torch.manual_seed(42)

device = torch.device("mps")

# Experiment hyperparameters.
parser = argparse.ArgumentParser()

parser.add_argument("--layers", type=int, default=4)
parser.add_argument("--epochs", type=int, default=5)

args = parser.parse_args()

epochs = args.epochs
batch_size = 8
learning_rate = 0.0004

text = Path("data/shakespeare.txt").read_text()[:200000]

# Split before tokenization and windowing.
split_idx = int(0.9 * len(text))

train_text = text[:split_idx]
val_text = text[split_idx:]

# Learn vocabulary exclusively from training data.
print("Training tokenizer...")

tokenizer = BPETokenizer()
tokenizer.train(train_text[:50000], 512)

print("Encoding datasets...")

train_ids = tokenizer.encode(train_text)
val_ids = tokenizer.encode(val_text)

config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        num_layers=args.layers
        )

train_loader = create_dataloader(
    train_ids,
    context_length=config.context_length,
    stride=64,
    batch_size=batch_size,
    shuffle=True,
    drop_last=True
)

# Separate, non-overlapping windows for evaluation.
train_eval_loader = create_dataloader(
    train_ids,
    context_length=config.context_length,
    stride=config.context_length,
    batch_size=batch_size,
    shuffle=False,
    drop_last=False
)

val_loader = create_dataloader(
    val_ids,
    context_length=config.context_length,
    stride=config.context_length,
    batch_size=batch_size,
    shuffle=False,
    drop_last=False
)

model = GPTModel(config).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=0.1
)

print(f"\nDevice: {device}")
print(f"Training tokens: {len(train_ids)}")
print(f"Validation tokens: {len(val_ids)}")
print(f"Batches per epoch: {len(train_loader)}")
print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

# Establish baseline before any weight updates.
train_loss = evaluate_loss(model, train_eval_loader, device)
val_loss = evaluate_loss(model, val_loader, device)

print(f"\nInitial train loss: {train_loss:.4f}")
print(f"Initial val loss:   {val_loss:.4f}")

start = time.perf_counter()
tokens_seen = 0

for epoch in range(1, epochs + 1):

    torch.manual_seed(42 + epoch)

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        train_step(
            model,
            inputs,
            targets,
            optimizer
        )

        tokens_seen += targets.numel()

    train_loss = evaluate_loss(
        model, train_eval_loader, device
    )

    val_loss = evaluate_loss(
        model, val_loader, device
    )

    print(
        f"Epoch {epoch}/{epochs} | "
        f"Train: {train_loss:.4f} | "
        f"Val: {val_loss:.4f} | "
        f"Val perplexity: {math.exp(val_loss):.2f}"
    )

    # Observe generation quality after each epoch.
    model.eval()

    prompt = "To be, or not to be"

    prompt_ids = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=device
    )

    output = generate(
        model,
        prompt_ids,
        max_new_tokens=40
    )

    print(tokenizer.decode(output[0].tolist()))
    print()

torch.mps.synchronize()

elapsed = time.perf_counter() - start

print(f"Total tokens seen: {tokens_seen}")
print(f"Total experiment time: {elapsed:.2f}s")
