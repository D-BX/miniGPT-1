import torch

from minigpt.arithmetic import (
    ArithmeticTokenizer,
    ArithmeticDataset,
    create_arithmetic_splits
)
from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from experiments.train_arithmetic import evaluate_accuracy


def main():

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    _, _, _, ood_pairs = create_arithmetic_splits()

    tokenizer = ArithmeticTokenizer()

    for mode in ["normal", "reversed"]:

        checkpoint = torch.load(
            f"checkpoints/arithmetic_{mode}_4layers_w3.pt",
            map_location="cpu",
            weights_only=True
        )

        model = GPTModel(GPTConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        model.eval()

        reverse = checkpoint["reverse"]

        dataset = ArithmeticDataset(
            ood_pairs,
            tokenizer,
            reverse=reverse,
            width=3
        )

        # Test whether the model learned to ignore
        # the hundreds column of each operand.
        for i, (a, b) in enumerate(ood_pairs):

            prompt, _ = dataset.examples[i]

            truncated_sum = (a % 100) + (b % 100)

            answer = str(truncated_sum).zfill(4)

            if reverse:
                answer = answer[::-1]

            dataset.examples[i] = (prompt, answer + "\n")

        accuracy = evaluate_accuracy(
            model,
            dataset,
            tokenizer,
            device,
            max_new_tokens=5
        )

        print(f"{mode}:")
        print(f"Truncated addition accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    main()
