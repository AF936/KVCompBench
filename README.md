# KVCompBench

**KV Cache Compression Benchmark**

KVCompBench is an open benchmark for KV cache compression in LLM serving. It evaluates codecs under consistent data layouts, frame boundaries, correctness requirements, and performance accounting — starting with **lossless compression** of BF16 and FP8 KV data.

<!-- report-site-link:start -->
**可视化benchmark报告：** [打开在线报告](https://af936.github.io/KVCompBench/)
<!-- report-site-link:end -->

📝 **First study:** [Lossless Compression of FP8 KV Caches: What Actually Helps?](https://hpdss-group.github.io/KVCompBench/blog/fp8-lossless-2026/)

💻 **Code and results:** the [`KVCompBench-lossless`](https://github.com/AF936/KVCompBench/tree/KVCompBench-lossless) branch

## What's available

The lossless release lives on the `KVCompBench-lossless` branch and already contains the full benchmark harness, codec plugins, and published results:

- **Byte-exact verification** — every measurement verifies that decoding reproduces the original KV pages bit for bit, including FP8 scales and metadata.
- **Real KV data** — BF16 and FP8 (E4M3FN / E5M2) KV caches from open models (Qwen, DeepSeek), covering K/V and shared-latent layouts.
- **Broad codec coverage** — 20+ lossless codecs (Zstd, LZ4, Snappy, ZipNN, the nvCOMP family, the LC family, and more) combined with 17 reversible preprocessing methods, compared by compression ratio and encode/decode throughput on CPU and GPU paths.
- **Configuration selection** — an adaptive preprocessing search (AutoSelection) with Pareto-frontier and knee-point analysis, published as an interactive report.
- **Published results** — verified RTX 5090 raw benchmarks and AutoSelection reports are included in the repository (`benchmark/output/`, `history/`).

## Quick start

See the [branch README](https://github.com/AF936/KVCompBench/blob/KVCompBench-lossless/ReadMe.md) for full installation and usage documentation. In short:

```bash
python3 kvbench.py --help
python3 kvbench.py codecs
python3 kvbench.py setup
python3 kvbench.py run --output benchmark/output/core_full
```

## Roadmap

1. Harden the lossless benchmark infrastructure and reproducible codec comparisons.
2. Extend verified BF16 / FP8 results, GPU codec backends, and integration with KV storage/serving systems.
3. Explore further KV compression approaches on top of the lossless foundation.

## Feedback

Questions and collaboration are welcome — please [open an issue](https://github.com/AF936/KVCompBench/issues).

## License

KVCompBench is released under the [BSD 3-Clause License](LICENSE).
