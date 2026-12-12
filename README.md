# KVCompBench

**Lossless compression benchmarking and configuration selection for LLM KV caches**

[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)


Compressing the KV cache is one of the most effective ways to cut the memory footprint and data-movement cost of LLM serving. Most widely used approaches quantize the cache and accept some loss of accuracy. KVCompBench studies the complementary, lossless route: codecs that reconstruct every byte exactly, carry no accuracy risk, and stack on top of quantized caches. It benchmarks user-supplied KV caches and tensor states under consistent frame boundaries, correctness checks, and timing rules. BF16 and scaled FP8 support semantic KV paging; other numeric tensor collections can use byte-oriented raw measurements.

## Key findings

- **Preprocessing matters as much as the codec.** Earlier experiments observed effective-throughput improvements of up to 34% and regressions exceeding 10%; these are historical observations, not guarantees for new inputs. AutoSelection searches codec and preprocessing combinations jointly and reports the Pareto frontier.
- **Lossless stacks on quantization.** Scaled FP8 E4M3FN/E5M2 caches (data and scales together) still compress losslessly with byte-exact reconstruction, so lossless compression composes with quantization instead of competing with it.
- **Every reported number is verified.** Each measured page is decompressed and checked byte for byte; unverified results are never reported.

## What KVCompBench covers

- **Data:** user-provided PyTorch, NumPy, Safetensors, raw bundles and byte streams, including nested K/V and heterogeneous states. See the exact compatibility boundaries in [input formats](benchmark/DATASETS.md).
- **Codecs:** 20+ CPU and GPU codecs, including Zstd, LZ4, Snappy, ZipNN, nvCOMP, and LC, combined with 17 reversible preprocessing configurations.
- **Metrics:** compression ratio and encode/decode throughput, with byte-exact verification of every measured page.
- **AutoSelection:** adaptive preprocessing search with Pareto-frontier and knee-point analysis.

Detailed documentation: [installation management](benchmark/compression_framework/INSTALLATION.md), [measurement caching](benchmark/compression_framework/MEASUREMENT_CACHE.md), [codec plugins](benchmark/compression_framework/PLUGINS.md), and [AutoSelection usage](benchmark/autoselection/README.md).


## Installation and quick start

A fresh clone does not require a preinstalled PyTorch, NumPy, Conda environment, or CUDA toolkit. The bootstrap uses the system Python only to create a project-local environment. It detects an NVIDIA driver on Linux x86-64 and otherwise creates a CPU environment. It does not modify the system Python or an existing Conda installation.

```bash
git clone --branch KVCompBench-lossless https://github.com/AF936/KVCompBench.git
cd KVCompBench
python3 scripts/setup_environment.py --plan
python3 scripts/setup_environment.py
```

Use `python` instead of `python3` on Windows. The CUDA preset installs the codec packages used by the published RTX 5090 result. Linux CPU installations include the packages that can be built without CUDA-only codecs; Windows and macOS use the portable core by default. The `core`, `cpu`, `rtx5090`, and `full` presets can be selected explicitly. To reproduce the published RTX 5090 package set, use:

```bash
python3 scripts/setup_environment.py --profile cuda13 --preset rtx5090
```

The node 3060 reference environment is recorded in [reference environment](benchmark/environments/rtx5090-3060-cuda13.json). The managed installer pins PyTorch 2.9.1 and NumPy 2.2.6 and records the resolved packages and compiler versions. Driver installation remains a host prerequisite. Detailed options and platform boundaries are documented in [installation management](benchmark/compression_framework/INSTALLATION.md).

Place inputs under `benchmark/input/<dataset-name>/`. An optional `README.md` in the same directory can describe the model, source data, capture procedure, software, hardware, device, and collection time. Copy `benchmark/settings.example.txt` to `benchmark/settings.txt`. When the dataset list is empty, supported inputs are discovered automatically. Common tensor fields, nested K/V values, mixed states, NumPy arrays, Safetensors files, and raw bundles do not need to be rewritten to a single `data` field. Inputs with axis metadata use semantic KV paging; other tensor collections can use byte-oriented raw measurements. See [input formats](benchmark/DATASETS.md) for configuration examples and compatibility limits.

```bash
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --cpu-only --validate-only
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --cpu-only
```

`--mode raw` measures native codecs only. `--mode preprocessing` first performs the same native measurements, then searches and measures reversible preprocessing configurations. The benchmark mode can also be set in `[benchmark]`; command-line values take precedence. Preprocessing parameters are configured in `[preprocessing]`, and execution resources in `[scheduler]`. Raw bundles support raw mode only.

```bash
python3 kvbench.py benchmark --mode preprocessing --settings benchmark/settings.txt
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --plan
```

Use `--output benchmark/output/my-run` to isolate an experiment; the default is `benchmark/output/latest`. Each output directory contains a unified `results.json`, internal native measurements, and optional preprocessing search state. Open `results.json` in the online report viewer. Benchmark runs do not generate `index.html`. Both modes emit the same result schema. Native measurements resume by fingerprint, while preprocessing resumes existing rounds with `round_mode = resume`; a new search starts with `new`.

The legacy `run`, `autoselect`, and `cli` entry points have been removed.

## Results viewer

The static site provides two independent entry points:

- **Published experiments** lists every `results.json` discovered under `show/`. Select an experiment and choose **Open report**, or choose **Use in Local results** to copy only the currently selected published result into the local report workspace. Copying a published result does not modify the published data and does not combine it with other experiments under `show/`.
- **Local results** accepts one or more `results.json` files in the browser. The merge selector remains available independently of **Use in Local results**. Newly added reports are selected automatically: one selected report opens unchanged with **Merge selected**, while two or more selected reports produce one combined report containing only the checked entries. Combined reports preserve a source label for every input, so datasets with the same ID remain distinguishable.

Files imported into or copied within the viewer remain in the browser. They are not uploaded or added to the published site, and browser copies are cleared by **Clear** or a page refresh. Results under `show/` remain available as published experiments. Performance charts use only complete, verified measurements, and verification state remains embedded in the same result file. The weighted throughput uses the experiment's `encode_weight`.

Build and open the site locally:

```bash
python3 scripts/build_report_site.py
python3 -m http.server 8000 --directory _site
```

Open `http://localhost:8000`. The generated `_site/` directory can also be deployed to GitHub Pages or another static host. It contains the viewer and selected `show/` results, but not private input data or internal benchmark state.

## Publishing an experiment

Copy a completed `benchmark/output/<experiment>/results.json` to `show/<experiment>/results.json`. A push to `KVCompBench-lossless` triggers the `Publish report website` workflow, which rebuilds the showcase index and deploys the site. The first result is selected by default, so a separate catalog edit is not required. See [show/README.md](show/README.md) for details.

Each result records the measurement machine's CPU/GPU, operating system, Python, PyTorch, NumPy, CUDA, and codec installation metadata. These fields are displayed with the input source information. Historical results that do not contain environment metadata remain empty rather than being filled from the current machine. Reports retain the Pareto plot, measurement tables, and lookup tables.

Each result also preserves the input dataset name, source, dtype, shape, page geometry, SHA-256, and raw-bundle record metadata. Charts and dataset descriptions use the same self-contained result file and do not require access to the original input.

## Repository layout

- `benchmark/input/`, `benchmark/output/`: local inputs and benchmark outputs.
- `benchmark/compression_framework/`: measurement, scheduling, result assembly, and codec runtime framework.
- `benchmark/compressors/`: codec adapters and pinned installation manifests.
- `benchmark/autoselection/`: preprocessing search and the shared report template.
- `viewer/`: published-showcase and local-result visualization site.
- `show/`: selected experiment results included in the published site.
- `scripts/`: bundle construction, result processing, environment setup, and publishing tools.
- `tests/`: local regression tests; commit scope is defined in [PUSH.md](PUSH.md).
- `history/`, `blog/`: historical experiment records and articles, not user input or default website content.

The legacy catalog, profile, and public-data download tools remain available for compatibility but are not part of the default workflow. The current workflow accepts user-provided inputs.

## Authors

- **Xinyang Liu** — lead developer and maintainer. Beijing Institute of Technology; joining the University of Chinese Academy of Sciences as a Ph.D. student.
- **Zedong Liu** — Institute of Computing Technology, Chinese Academy of Sciences.
- **Xinyang Ma** — Institute of Computing Technology, Chinese Academy of Sciences.
- **Dingwen Tao** — Institute of Computing Technology, Chinese Academy of Sciences.

KVCompBench is developed by the High-Performance Data Systems and Software Group (HPDSS) at the Institute of Computing Technology, Chinese Academy of Sciences.


## License

KVCompBench is released under the [BSD 3-Clause License](LICENSE).
