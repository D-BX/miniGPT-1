# MiniGPT-1 blog figures

Extract these files into the repository root. The archive adds only the plotting script, five CSV files, eight figures, and this note.

To recreate all images:
```bash
python -m pip install matplotlib numpy
python -m experiments.plot_results
```

PNG files are 300 dpi; SVG files are vector graphics with editable text.

## Data provenance

- language_loss.csv: extracted from the supplied full_pretrain.log, all epochs including the initial evaluation.
- training_throughput.csv: transcribed from the initial CPU/MPS benchmark output in the project conversation (batch 8, four layers, FP32, four CPU threads, 50 measured steps after warmup). Single exploratory run; later timing measurements varied.
- kv_speedup.csv: transcribed from the final dynamic KV cache inference benchmark output; reported median paired speedups across five repeats, batch 1, 32 generated tokens.
- arithmetic_learning.csv: normal values extracted from arithmetic_normal.log; reversed values transcribed from the provided reversed training output. Accuracy is recorded at the precision printed by the original script. One seed per configuration.
- arithmetic_generalization.csv: exact-match counts derived from the reported fixed-width evaluations (813 two-digit test examples, 1,000 three-digit examples), including the truncated-addition diagnostic.

No experiments were rerun to create these figures. The reported hardware speedups reflect the tested model and workload, not a universal hardware ranking. Arithmetic results do not establish the model's internal computational mechanism.
