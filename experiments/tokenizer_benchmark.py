from pathlib import Path
from time import perf_counter
from statistics import median

import tiktoken

from minigpt.tokenizer import (
    CharTokenizer,
    ByteTokenizer,
    BPETokenizer
)


def measure_time(function, argument, repeats=5):
    """Measure median execution time across multiple runs."""

    # Warm up before measuring execution time.
    function(argument)

    times = []

    for _ in range(repeats):
        start = perf_counter()
        function(argument)
        times.append(perf_counter() - start)

    return median(times) * 1000


def benchmark(name, tokenizer, text):
    """Evaluate compression, speed and reconstruction accuracy."""

    tokens = tokenizer.encode(text)

    original_bytes = len(text.encode("utf-8"))
    num_tokens = len(tokens)

    return {
        "name": name,
        "vocab_size": (
            tokenizer.n_vocab
            if hasattr(tokenizer, "n_vocab")
            else tokenizer.vocab_size
            ),
        "tokens": num_tokens,
        "bytes_per_token": original_bytes / num_tokens,
        "encode_ms": measure_time(tokenizer.encode, text),
        "decode_ms": measure_time(tokenizer.decode, tokens),
        "lossless": tokenizer.decode(tokens) == text
    }


def main():
    text = Path("data/shakespeare.txt").read_text(
        encoding="utf-8"
    )

    train_text = text[:50000]
    test_text = text[50000:60000]

    # Learn vocabulary using the training portion only.
    char_tokenizer = CharTokenizer(train_text)
    byte_tokenizer = ByteTokenizer()

    bpe_tokenizer = BPETokenizer()

    print("Training custom BPE tokenizer...")

    start = perf_counter()
    bpe_tokenizer.train(train_text, vocab_size=512)
    training_time = perf_counter() - start

    print(f"BPE training time: {training_time:.2f}s\n")

    # Load a tokenizer whose merge rules are already learned.
    gpt2_tokenizer = tiktoken.get_encoding("gpt2")

    tokenizers = [
        ("Character", char_tokenizer),
        ("Byte", byte_tokenizer),
        ("Custom BPE", bpe_tokenizer),
        ("GPT-2 BPE", gpt2_tokenizer)
    ]

    for name, tokenizer in tokenizers:
        results = benchmark(name, tokenizer, test_text)

        print(f"--- {name} ---")

        for key, value in results.items():
            if key == "name":
                continue

            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

        print()


if __name__ == "__main__":
    main()
