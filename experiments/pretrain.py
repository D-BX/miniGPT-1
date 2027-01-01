import math
import time
import torch
import argparse

from pathlib import Path
from dataclasses import asdict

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
parser.add_argument("--epochs", type=int, default=15)

args = parser.parse_args()

epochs = args.epochs
batch_size = 8
learning_rate = 0.0004

# Load the entire corpus.
text = Path("data/shakespeare.txt").read_text()

# Split before tokenization and windowing to prevent data leakage.
train_end = int(0.90 * len(text))
val_end = int(0.95 * len(text))

train_text = text[:train_end]
val_text = text[train_end:val_end]
test_text = text[val_end:]

print(f"Corpus characters: {len(text):,}")
print(f"Training characters: {len(train_text):,}")
print(f"Validation characters: {len(val_text):,}")
print(f"Test characters: {len(test_text):,}")

# Learn vocabulary exclusively from training data.
print("\nTraining tokenizer...")

tokenizer = BPETokenizer()
tokenizer.train(train_text[:50000], 512)

print("Encoding training dataset...")
train_ids = tokenizer.encode(train_text)

print("Encoding validation dataset...")
val_ids = tokenizer.encode(val_text)

# Reserve test_text for final evaluation.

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

# Create a directory for model checkpoints.
checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(exist_ok=True)

checkpoint_path = checkpoint_dir / (
    f"minigpt_{args.layers}layers_full.pt"
)

best_val_loss = float("inf")

print(f"\nDevice: {device}")
print(f"Training tokens: {len(train_ids):,}")
print(f"Validation tokens: {len(val_ids):,}")
print(f"Batches per epoch: {len(train_loader)}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Establish baseline before any weight updates.
train_loss = evaluate_loss(model, train_eval_loader, device)
val_loss = evaluate_loss(model, val_loader, device)

print(f"\nInitial train loss: {train_loss:.4f}")
print(f"Initial val loss:   {val_loss:.4f}")

torch.mps.synchronize()

start = time.perf_counter()
tokens_seen = 0

for epoch in range(1, epochs + 1):

    torch.manual_seed(42 + epoch)

    epoch_start = time.perf_counter()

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

    torch.mps.synchronize()

    epoch_elapsed = time.perf_counter() - epoch_start

    print(
        f"\nEpoch {epoch}/{epochs} | "
        f"Train: {train_loss:.4f} | "
        f"Val: {val_loss:.4f} | "
        f"Val perplexity: {math.exp(val_loss):.2f} | "
        f"Time: {epoch_elapsed:.2f}s"
    )

    # Save only when validation performance improves.
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "config": asdict(config),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "tokenizer_merges": tokenizer.merges,
                "tokenizer_vocab": tokenizer.vocab,
                "epoch": epoch,
                "val_loss": val_loss,
                "tokens_seen": tokens_seen
            },
            checkpoint_path
        )

        print(f"Saved best checkpoint: {val_loss:.4f}")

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

print("\n--- Training Summary ---")
print(f"Total tokens seen: {tokens_seen:,}")
print(f"Total experiment time: {elapsed:.2f}s")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Best validation perplexity: {math.exp(best_val_loss):.2f}")
print(f"Checkpoint saved to: {checkpoint_path}")