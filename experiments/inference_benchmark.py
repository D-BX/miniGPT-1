import time
import torch

from statistics import median

from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.generation import generate, generate_cached


def synchronize(device):

    if device.type == "mps":
        torch.mps.synchronize()


def measure(fn, model, tokens, num_new_tokens, device):

    synchronize(device)

    start = time.perf_counter()

    output = fn(model, tokens, num_new_tokens)

    synchronize(device)

    elapsed = time.perf_counter() - start

    return elapsed, output


def benchmark(device_name, prompt_length, num_new_tokens=32):

    torch.manual_seed(42)

    device = torch.device(device_name)

    model = GPTModel(GPTConfig()).to(device)
    model.eval()

    tokens = torch.randint(
        0,
        model.config.vocab_size,
        (1, prompt_length)
    ).to(device)

    methods = {
        "Uncached": generate,
        "Cached": generate_cached
    }

    timings = {
        "Uncached": [],
        "Cached": []
    }

    speedups = []

    # Warm up both execution paths.
    for fn in methods.values():

        for _ in range(2):
            fn(model, tokens, num_new_tokens)

    synchronize(device)

    repeats = 5

    for run in range(repeats):

        # Alternate order to reduce systematic timing bias.
        order = (
            ["Uncached", "Cached"]
            if run % 2 == 0
            else ["Cached", "Uncached"]
        )

        outputs = {}
        run_times = {}

        for name in order:

            elapsed, output = measure(
                methods[name],
                model,
                tokens,
                num_new_tokens,
                device
            )

            timings[name].append(elapsed)
            run_times[name] = elapsed
            outputs[name] = output

        # Ensure both implementations generated
        # identical token sequences.
        assert torch.equal(
            outputs["Uncached"],
            outputs["Cached"]
        ), "Generation mismatch"

        speedups.append(
            run_times["Uncached"] / run_times["Cached"]
        )

    print(
        f"\nDevice: {device_name} | "
        f"Prompt: {prompt_length} | "
        f"New tokens: {num_new_tokens}"
    )

    for name, times in timings.items():

        elapsed = median(times)

        print(
            f"{name:8s} | "
            f"Time: {elapsed * 1000:.2f}ms | "
            f"Tokens/sec: {num_new_tokens / elapsed:.2f}"
        )

    print(f"Median speedup: {median(speedups):.2f}x")


if __name__ == "__main__":

    devices = ["cpu"]

    if torch.backends.mps.is_available():
        devices.append("mps")

    for device in devices:

        for prompt_length in [16, 64, 96, 112]:

            benchmark(
                device,
                prompt_length,
                num_new_tokens=32
            )
