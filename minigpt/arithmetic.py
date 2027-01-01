import random
import torch

from torch.utils.data import Dataset


class ArithmeticTokenizer:

    def __init__(self):

        self.vocab = list("0123456789+=\n") + ["<PAD>"]

        self.token_to_id = {
            token: i
            for i, token in enumerate(self.vocab)
        }

        self.pad_id = self.token_to_id["<PAD>"]

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text):
        return [self.token_to_id[c] for c in text]

    def decode(self, ids):
        return "".join(
            self.vocab[i] for i in ids
        )


def create_arithmetic_splits(seed=42):

    rng = random.Random(seed)

    # Represent each unordered operand pair once.
    pairs = [
        (a, b)
        for a in range(10, 100)
        for b in range(a, 100)
    ]

    rng.shuffle(pairs)

    train_end = int(0.80 * len(pairs))
    val_end = int(0.90 * len(pairs))

    train_pairs = pairs[:train_end]
    val_pairs = pairs[train_end:val_end]
    test_pairs = pairs[val_end:]

    def expand_pairs(pairs):

        examples = []

        for a, b in pairs:

            examples.append((a, b))

            if a != b:
                examples.append((b, a))

        return examples

    # Sample 1,000 distinct ordered three-digit problems.
    ood_indices = rng.sample(range(900 * 900), 1000)

    ood_pairs = [
        (100 + i // 900, 100 + i % 900)
        for i in ood_indices
    ]

    return (
        expand_pairs(train_pairs),
        expand_pairs(val_pairs),
        expand_pairs(test_pairs),
        ood_pairs
    )


class ArithmeticDataset(Dataset):

    def __init__(self, pairs, tokenizer, reverse=False, width=0):

        self.pairs = pairs
        self.tokenizer = tokenizer
        self.reverse = reverse
        self.width = width

        self.examples = [
            self.format_example(a, b)
            for a, b in pairs
        ]

        self.sequence_length = max(
            len(prompt + answer) - 1
            for prompt, answer in self.examples
        )

    def format_example(self, a, b):

        left = str(a)
        right = str(b)
        answer = str(a + b)

        # Optionally use fixed-width numeric representations.
        if self.width > 0:

            left = left.zfill(self.width)
            right = right.zfill(self.width)

            # Addition can produce an extra result digit.
            answer = answer.zfill(self.width + 1)

        if self.reverse:

            left = left[::-1]
            right = right[::-1]
            answer = answer[::-1]

        prompt = f"{left}+{right}="
        answer = answer + "\n"

        return prompt, answer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):

        prompt, answer = self.examples[index]

        tokens = self.tokenizer.encode(prompt + answer)

        inputs = tokens[:-1]
        targets = tokens[1:]

        # Ignore loss on positions that predict
        # the arithmetic question instead of its answer.
        for i in range(len(prompt) - 1):
            targets[i] = -100

        padding = self.sequence_length - len(inputs)

        inputs += [self.tokenizer.pad_id] * padding

        # Ignore padding positions in the loss.
        targets += [-100] * padding

        return (
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long)
        )
