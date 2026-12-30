import time
import torch

from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.training import train_step
from minigpt.attention import MultiHeadAttention
from statistics import median


def synchronize(device):

    # GPU operations can execute asynchronously.
    # Wait for completion before measuring time.
    if device.type == "mps":
        torch.mps.synchronize()


def benchmark(device_name, context_length, batch_size=8, embedding_dim=128, num_layers=4, use_sdpa=False):

    torch.manual_seed(42)

    device = torch.device(device_name)

    config = GPTConfig(
        context_length=context_length,
        embedding_dim=embedding_dim,
        num_layers=num_layers
    )

    model = GPTModel(config).to(device)
    for module in model.modules():
        if isinstance(module, MultiHeadAttention):
            module.use_sdpa = use_sdpa

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004
    )

    # Synthetic inputs isolate model computation
    # from tokenization and data loading.
    tokens = torch.randint(
        0,
        config.vocab_size,
        (batch_size, context_length + 1),
        device=device
    )

    inputs = tokens[:, :-1].contiguous()
    targets = tokens[:, 1:].contiguous()

    warmup_steps = 10
    measured_steps = 50

    # Avoid including initialization and warmup costs.
    for _ in range(warmup_steps):
        train_step(model, inputs, targets, optimizer)

    synchronize(device)

    start = time.perf_counter()

    for _ in range(measured_steps):
        train_step(model, inputs, targets, optimizer)

    synchronize(device)

    elapsed = time.perf_counter() - start

    total_tokens = measured_steps * inputs.numel()

    print(
        f"{'SDPA' if use_sdpa else 'Naive':5s} | "
        f"{device_name:4s} | "
        f"Batch: {batch_size:2d} | "
        f"Dim: {embedding_dim:3d} | "
        f"Layers: {num_layers} | "
        f"Context: {context_length:3d} | "
        f"Step: {elapsed / measured_steps * 1000:.2f}ms | "
        f"Tokens/sec: {total_tokens / elapsed:,.0f}"
    )
    return total_tokens / elapsed


if __name__ == "__main__":

    print("CPU threads:", torch.get_num_threads())

    devices = ["cpu"]

    if torch.backends.mps.is_available():
        devices.append("mps")

    repeats = 5

    for device in devices:

        for context_length in [32, 64, 128, 256]:

            naive_results = []
            sdpa_results = []
            speedups = []

            for run in range(repeats):

                # Alternate execution order to reduce bias.
                order = (
                    [False, True]
                    if run % 2 == 0
                    else [True, False]
                )

                results = {}

                for use_sdpa in order:

                    throughput = benchmark(
                        device,
                        context_length,
                        batch_size=8,
                        embedding_dim=128,
                        num_layers=4,
                        use_sdpa=use_sdpa
                    )

                    results[use_sdpa] = throughput

                naive_results.append(results[False])
                sdpa_results.append(results[True])

                speedups.append(
                    results[True] / results[False]
                )

            print("\n--- Benchmark Summary ---")

            print(f"Device: {device}")
            print(f"Context: {context_length}")

            print(
                f"Naive median: "
                f"{median(naive_results):,.0f} tokens/sec"
            )

            print(
                f"SDPA median: "
                f"{median(sdpa_results):,.0f} tokens/sec"
            )

            print(
                f"Median paired speedup: "
                f"{median(speedups):.3f}x"
            )

            print(
                f"Speedup range: "
                f"{min(speedups):.3f}x - "
                f"{max(speedups):.3f}x\n"
            )