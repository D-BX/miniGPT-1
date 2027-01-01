import torch

from minigpt.arithmetic import (
    ArithmeticTokenizer,
    ArithmeticDataset,
    create_arithmetic_splits
)

from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.generation import generate
from experiments.train_arithmetic import evaluate_accuracy


def evaluate_checkpoint(path):

    device = torch.device("mps")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    config = GPTConfig(**checkpoint["config"])

    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    tokenizer = ArithmeticTokenizer()

    reverse = checkpoint["reverse"]
    width = checkpoint.get("width", 0)

    _, _, test_pairs, ood_pairs = create_arithmetic_splits()

    test_dataset = ArithmeticDataset(
        test_pairs,
        tokenizer,
        reverse=reverse,
        width=width
    )

    ood_dataset = ArithmeticDataset(
        ood_pairs,
        tokenizer,
        reverse=reverse,
        width=width
    )

    test_accuracy = evaluate_accuracy(
        model,
        test_dataset,
        tokenizer,
        device,
        max_new_tokens=width + 2 if width else 4
    )

    ood_accuracy = evaluate_accuracy(
        model,
        ood_dataset,
        tokenizer,
        device,
        max_new_tokens=width + 2 if width else 4
    )

    mode = "Reversed" if reverse else "Normal"

    print(f"\n--- {mode} digit order ---")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print(f"Validation accuracy: {checkpoint['val_accuracy']:.2%}")
    print(f"Two-digit test accuracy: {test_accuracy:.2%}")
    print(f"Three-digit OOD accuracy: {ood_accuracy:.2%}")
    print("Fixed width:", width)

    print("\nExample predictions:")

    problems = [
        (57, 28),
        (99, 99),
        (137, 248),
        (456, 789),
        (999, 999)
    ]

    for a, b in problems:

        prompt, expected = test_dataset.format_example(a, b)

        tokens = torch.tensor(
            [tokenizer.encode(prompt)],
            dtype=torch.long,
            device=device
        )

        output = generate(
            model,
            tokens,
            max_new_tokens=5
        )

        prediction = tokenizer.decode(
            output[0, tokens.shape[1]:].tolist()
        )

        prediction = prediction.split("\n")[0]

        # Convert back to normal digit order for display.
        if reverse:
            prediction = prediction[::-1]

        print(
            f"{a} + {b} | "
            f"Expected: {a + b} | "
            f"Predicted: {prediction}"
        )


if __name__ == "__main__":

    evaluate_checkpoint(
        "checkpoints/arithmetic_normal_4layers.pt"
    )

    evaluate_checkpoint(
        "checkpoints/arithmetic_reversed_4layers.pt"
    )
    evaluate_checkpoint(
        "checkpoints/arithmetic_normal_4layers_w3.pt"
    )

    evaluate_checkpoint(
        "checkpoints/arithmetic_reversed_4layers_w3.pt"
    )
