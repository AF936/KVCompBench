# KVCompBench

**KV Cache Compression Benchmark**

KVCompBench is an open benchmark for KV cache compression in LLM serving. It evaluates codecs under consistent data layouts, frame boundaries, correctness requirements, and performance accounting — starting with **lossless compression** of BF16 and FP8 KV data.

<!-- report-site-link:start -->
**Interactive benchmark report:** [Open online report](https://AF936.github.io/KVCompBench/)
<!-- report-site-link:end -->

<!-- research-blog-link:start -->
**Research blog:** [Lossless compression of scaled FP8 KV caches](https://AF936.github.io/KVCompBench/blog/fp8-lossless-2026/)
<!-- research-blog-link:end -->

💻 **Data, code and results:** the [`KVCompBench-lossless`](https://github.com/hpdss-group/KVCompBench/tree/KVCompBench-lossless) branch

## What's available

The lossless release lives on the `KVCompBench-lossless` branch and already contains the full benchmark harness, codec plugins, and current reports:

- **Byte-exact verification** — every measurement verifies that decoding reproduces the original KV pages bit for bit, including FP8 scales and metadata.
- **Real KV data** — BF16 and FP8 (E4M3FN / E5M2) KV caches from open models (Qwen, DeepSeek), covering K/V and shared-latent layouts.
- **Broad codec coverage** — 20+ lossless codecs (Zstd, LZ4, Snappy, ZipNN, the nvCOMP family, the LC family, and more) combined with 17 reversible preprocessing methods, compared by compression ratio and encode/decode throughput on CPU and GPU paths.
- **Configuration selection** — an adaptive preprocessing search (AutoSelection) with Pareto-frontier and knee-point analysis, published as an interactive report.
- **Current reports** — selected raw benchmark and combined BF16/FP8 AutoSelection results are published by copying completed outputs to `show/<experiment>/results.json`; pushes to `KVCompBench-lossless` rebuild the interactive website.

## Results viewer

The online report provides two entry points:

- **Published experiments** lists results published under `show/`. **Open report** opens the selected result. **Use in Local results** copies only that report, unchanged, into the local collection and does not combine it with other published results.
- **Local results** accepts one or more `results.json` files through the file picker or drag and drop. Files remain in the browser and are never uploaded.

Select reports with the checkboxes and choose **Merge selected**. One selected report opens unchanged; two or more are merged into one view with source labels for each input. **Select all** and **Clear selection** control the comparison set. Merge selection is independent of **Use in Local results**.

Local results are session-only. **Clear** removes them, and refreshing the page clears all imported and copied reports.

## Quick start

See the [branch README](https://github.com/hpdss-group/KVCompBench/blob/KVCompBench-lossless/README.md) for complete installation, input, and benchmark instructions. A fresh clone uses a project-local environment and does not require a preinstalled PyTorch, NumPy, Conda environment, or CUDA toolkit.

```bash
git clone --branch KVCompBench-lossless https://github.com/AF936/KVCompBench.git
cd KVCompBench
python3 scripts/setup_environment.py --plan
python3 scripts/setup_environment.py
```

On Windows, use `python` instead of `python3`. The setup script detects an NVIDIA driver on Linux x86-64 and otherwise creates a CPU environment. To reproduce the published RTX 5090 package set, use `python3 scripts/setup_environment.py --profile cuda13 --preset rtx5090`. See the branch README for input preparation, benchmark modes, and output options.

## Roadmap

1. Harden the lossless benchmark infrastructure and reproducible codec comparisons.
2. Extend verified BF16 / FP8 results, GPU codec backends, and integration with KV storage/serving systems.
3. Explore further KV compression approaches on top of the lossless foundation.

## Feedback

Questions and collaboration are welcome — please [open an issue](https://github.com/hpdss-group/KVCompBench/issues).

## License

KVCompBench is released under the [BSD 3-Clause License](LICENSE).
