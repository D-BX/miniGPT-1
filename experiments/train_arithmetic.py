import time
import argparse
import torch

from pathlib import Path
from dataclasses import asdict
from torch.utils.data import DataLoader

from minigpt.arithmetic import (
    ArithmeticTokenizer,
    ArithmeticDataset,
    create_arithmetic_splits
)

from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.training import train_step
from minigpt.generation import generate


@torch.no_grad()
def evaluate_accuracy(
    model,
    dataset,
    tokenizer,
    device,
    batch_size=64,
    max_new_tokens=4
):

    model.eval()

    correct = 0
    total = 0

    for start in range(0, len(dataset), batch_size):

        examples = dataset.examples[
            start:start + batch_size
        ]

        prompts = [
            tokenizer.encode(prompt)
            for prompt, answer in examples
        ]

        tokens = torch.tensor(
            prompts,
            dtype=torch.long,
            device=device
        )

        prompt_length = tokens.shape[1]

        outputs = generate(
            model,
            tokens,
            max_new_tokens=max_new_tokens
        )

        # Remove the original question.
        predictions = outputs[:, prompt_length:]

        for prediction, (_, answer) in zip(
            predictions.tolist(),
            examples
        ):

            predicted_text = tokenizer.decode(prediction)

            # Require a complete, newline-terminated answer.
            if "\n" in predicted_text:

                predicted_answer = predicted_text.split("\n")[0]

                if predicted_answer == answer.strip():
                    correct += 1

            total += 1

    return correct / total


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--width", type=int, default=0)

    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device("mps")

    tokenizer = ArithmeticTokenizer()

    train_pairs, val_pairs, _, _ = create_arithmetic_splits()

    train_dataset = ArithmeticDataset(
        train_pairs,
        tokenizer,
        reverse=args.reverse,
        width=args.width
    )

    val_dataset = ArithmeticDataset(
        val_pairs,
        tokenizer,
        reverse=args.reverse,
        width=args.width
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(42)
    )

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=16,
        embedding_dim=128,
        num_heads=4,
        num_layers=args.layers,
        dropout=0.1
    )

    model = GPTModel(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004,
        weight_decay=0.1
    )

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    mode = "reversed" if args.reverse else "normal"

    suffix = f"_w{args.width}" if args.width else ""

    checkpoint_path = checkpoint_dir / (
        f"arithmetic_{mode}_{args.layers}layers{suffix}.pt"
    )

    best_accuracy = -1.0

    print("Device:", device)
    print("Digit order:", mode)
    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(val_dataset))
    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    max_new_tokens = args.width + 2 if args.width else 4

    initial_accuracy = evaluate_accuracy(
        model,
        val_dataset,
        tokenizer,
        device,
        max_new_tokens=max_new_tokens
    )

    print(f"\nInitial accuracy: {initial_accuracy:.2%}")

    torch.mps.synchronize()
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        total_loss = 0.0
        total_targets = 0

        for inputs, targets in train_loader:

            # Count only positions contributing to loss.
            valid_targets = (targets != -100).sum().item()

            inputs = inputs.to(device)
            targets = targets.to(device)

            loss = train_step(
                model,
                inputs,
                targets,
                optimizer
            )

            total_loss += loss * valid_targets
            total_targets += valid_targets

        train_loss = total_loss / total_targets

        accuracy = evaluate_accuracy(
            model,
            val_dataset,
            tokenizer,
            device,
            max_new_tokens=max_new_tokens
        )

        print(
            f"Epoch {epoch:2d}/{args.epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Val accuracy: {accuracy:.2%}"
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            torch.save(
                {
                    "config": asdict(config),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "reverse": args.reverse,
                    "epoch": epoch,
                    "val_accuracy": accuracy,
                    "width": args.width
                },
                checkpoint_path
            )

    torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    print("\n--- Training Summary ---")
    print(f"Best validation accuracy: {best_accuracy:.2%}")
    print(f"Experiment time: {elapsed:.2f}s")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
