import math
import torch

from pathlib import Path

from minigpt.checkpoint import load_checkpoint
from minigpt.dataset import create_dataloader
from minigpt.training import evaluate_loss


device = torch.device("mps")

model, tokenizer = load_checkpoint(
    "checkpoints/minigpt_4layers_full.pt",
    device=device
)

text = Path("data/shakespeare.txt").read_text()

# Retrieve the untouched final 5% of the corpus.
test_text = text[int(0.95 * len(text)):]

test_ids = tokenizer.encode(test_text)

test_loader = create_dataloader(
    test_ids,
    context_length=model.config.context_length,
    stride=model.config.context_length,
    batch_size=8,
    shuffle=False,
    drop_last=False
)

test_loss = evaluate_loss(
    model,
    test_loader,
    device
)

print("Test characters:", len(test_text))
print("Test tokens:", len(test_ids))
print("Evaluated target tokens:",
      len(test_loader.dataset) * model.config.context_length)
print(f"Test loss: {test_loss:.4f}")
print(f"Test perplexity: {math.exp(test_loss):.2f}")
