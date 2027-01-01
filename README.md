# MiniGPT-1

A GPT-style language model implemented from scratch in PyTorch, exploring transformer architecture, hardware efficiency, and mathematical generalization on an Apple M4 MacBook Air.

Inspired by Sebastian Raschka's *Build a Large Language Model (From Scratch)*, this project extends the standard GPT implementation through performance benchmarking and controlled arithmetic learning experiments.

## Implementation

- Custom byte-pair encoding (BPE) tokenizer
- Causal multi-head attention, layer normalization, GELU, and residual connections
- Autoregressive training and text generation
- Temperature and top-k sampling
- Scaled dot-product attention (SDPA) and dynamic KV caching
- Checkpointing and model evaluation
- 67 passing unit tests

## Results

### Language Modeling

Trained a 938,752-parameter transformer on the Tiny Shakespeare corpus.

| Metric | Result |
|---|---:|
| Training tokens processed | 15.84M |
| Training experiment time | 223.70s |
| Validation perplexity | 16.84 |
| Test perplexity | 21.04 |
| BPE token count reduction | 51.57% |

### Hardware Performance

Benchmarked CPU and MPS execution across model sizes, context lengths, and attention implementations.

- Peak measured GPU training throughput of 90,849 tokens/sec.
- Up to 4.46x CPU inference speedup using KV caching.
- Cached CPU inference outperformed MPS across all tested single-sequence generation configurations.

### Mathematical Generalization

Trained separate 796,928-parameter transformers on two-digit addition problems to investigate how numerical representation affects learning and generalization.

| Representation | Epochs to 100% validation | Two-digit test | Three-digit test |
|---|---:|---:|---:|
| Normal | 14 | 99.88% | 0% |
| Reversed | 6 | 99.88% | 0% |
| Fixed-width normal | 12 | 100% | 0% |
| Fixed-width reversed | 11 | 100% | 0% |

Reversing variable-width digits reduced the epochs required to reach perfect validation accuracy by 57.14%. However, all models failed to generalize to three-digit operands.

Further error analysis revealed that the fixed-width reversed model predicted the sum of the last two digits of each operand in 74.5% of three-digit problems, providing evidence of shortcut learning.

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

```bash
# Pretrain language model
python -m experiments.pretrain

# Run hardware and inference benchmarks
python -m experiments.hardware_benchmark
python -m experiments.inference_benchmark

# Train arithmetic model
python -m experiments.train_arithmetic --epochs 30
```

Training scripts currently target Apple Silicon through MPS.

## Repository Structure

```text
minigpt/       Transformer architecture and core components
experiments/   Training, benchmarking, and evaluation
tests/         Unit tests
data/          Training corpus
results/       Experimental logs
```

## References

- Sebastian Raschka — *Build a Large Language Model (From Scratch)*
- Andrej Karpathy — Tiny Shakespeare dataset
