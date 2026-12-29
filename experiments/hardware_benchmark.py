import time
import torch

from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.training import train_step


def synchronize(device):

    # GPU operations can execute asynchronously.
    # Wait for completion before measuring time.
    if device.type == "mps":
        torch.mps.synchronize()


def benchmark(device_name, context_length, batch_size=8):

    torch.manual_seed(42)

    device = torch.device(device_name)

    config = GPTConfig(
        context_length=context_length,
        num_layers=4
    )

    model = GPTModel(config).to(device)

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
        f"{device_name:4s} | "
        f"Context: {context_length:3d} | "
        f"Time: {elapsed:.3f}s | "
        f"Step: {elapsed / measured_steps * 1000:.2f}ms | "
        f"Tokens/sec: {total_tokens / elapsed:,.0f}"
    )


if __name__ == "__main__":

    print("CPU threads:", torch.get_num_threads())

    devices = ["cpu"]

    if torch.backends.mps.is_available():
        devices.append("mps")

    for device in devices:

        for context_length in [32, 64, 128, 256]:
            benchmark(device, context_length)
