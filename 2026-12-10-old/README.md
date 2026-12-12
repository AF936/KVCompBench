# KVCompBench

**Lossless compression benchmarking and configuration selection for LLM KV caches**

[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Interactive report](https://img.shields.io/badge/report-interactive-green.svg)](https://af936.github.io/KVCompBench/)

<!-- report-site-link:start -->
**Interactive benchmark report:** [Open online report](https://af936.github.io/KVCompBench/)
<!-- report-site-link:end -->

Compressing the KV cache is one of the most effective ways to cut the memory footprint and data-movement cost of LLM serving. Most widely used approaches quantize the cache and accept some loss of accuracy. KVCompBench studies the complementary, lossless route: codecs that reconstruct every byte exactly, carry no accuracy risk, and stack on top of quantized caches. It benchmarks BF16 caches and scaled FP8 caches under one consistent set of data layouts, frame boundaries, correctness checks, and timing rules.

## Key findings

- **Preprocessing matters as much as the codec.** Across the benchmark, choosing the right reversible preprocessing configuration improves effective throughput by up to 34%, while a poor choice costs more than 10%. AutoSelection searches codec and preprocessing combinations jointly and reports the Pareto frontier.
- **Lossless stacks on quantization.** Scaled FP8 E4M3FN/E5M2 caches (data and scales together) still compress losslessly with byte-exact reconstruction, so lossless compression composes with quantization instead of competing with it.
- **Every reported number is verified.** Each measured page is decompressed and checked byte for byte; unverified results are never reported.

## What KVCompBench covers

- **Data:** Qwen and DeepSeek KV caches, including BF16 and scaled FP8 E4M3FN/E5M2, with K/V and shared-latent layouts.
- **Codecs:** 20+ CPU and GPU codecs, including Zstd, LZ4, Snappy, ZipNN, nvCOMP, and LC, combined with 17 reversible preprocessing configurations.
- **Metrics:** compression ratio and encode/decode throughput, with byte-exact verification of every measured page.
- **AutoSelection:** adaptive preprocessing search with Pareto-frontier and knee-point analysis.

Detailed documentation: [installation management](benchmark/compression_framework/INSTALLATION.md), [measurement caching](benchmark/compression_framework/MEASUREMENT_CACHE.md), [codec plugins](benchmark/compression_framework/PLUGINS.md), and [AutoSelection usage](benchmark/autoselection/README.md).

## Public dataset

[Download KVCompBench-KV on Hugging Face](https://huggingface.co/datasets/AF936/KVCompBench-KV): six BF16/scaled-FP8 inputs, with capture provenance, data licence and integrity manifest. See [download and verification instructions](benchmark/DATASETS.md).

```bash
python3 kvbench.py data download
python3 kvbench.py data verify
```

Downloads use a pinned dataset revision and check file sizes and SHA-256. Existing verified files are reused; mismatched inputs are preserved unless replacement is explicitly requested.

## Quick start

Use the root-level `kvbench.py` entry point with 64-bit Python 3.10 or later. On Linux, use `python3`; on Windows, use `python` or `py -3`.

```bash
python3 kvbench.py --help
python3 kvbench.py codecs
python3 kvbench.py setup
python3 kvbench.py run --cpu-only --codecs identity,gzip,zlib,bz2,lzma --validate-only --output benchmark/output/core_validation
python3 kvbench.py run --cpu-only --codecs identity,gzip,zlib,bz2,lzma --output benchmark/output/core_full
python3 kvbench.py cli list
```

Download the public inputs with `python3 kvbench.py data download`, or place compatible input tensors in `benchmark/input/` and edit the dataset sections of `benchmark/settings.txt` before validation. The CPU commands above explicitly restrict codec selection and execution paths. Adjust scheduler worker counts to the available resources.

The basic setup creates a project-local CPU environment with CPU PyTorch and core dependencies. Optional codecs are installed separately. Setup records the environment in `benchmark/settings.txt`; an existing interpreter can be selected through `environment.python`.


## Authors

- **Xinyang Liu** — lead developer and maintainer. Beijing Institute of Technology; joining the University of Chinese Academy of Sciences as a Ph.D. student.
- **Zedong Liu** — Institute of Computing Technology, Chinese Academy of Sciences.
- **Xinyang Ma** — Institute of Computing Technology, Chinese Academy of Sciences.
- **Dingwen Tao** — Institute of Computing Technology, Chinese Academy of Sciences.

KVCompBench is developed by the High-Performance Data Systems and Software Group (HPDSS) at the Institute of Computing Technology, Chinese Academy of Sciences.

## Reference

The sections below are the complete operating reference for the benchmark: codec installation and selection, input data and paging, measurement and resume rules, output layout, and the report website pipeline.

## Core and optional codecs

`setup` without `--codecs` installs identity, gzip, zlib, bz2, and lzma in the CPU profile. Installation selection and measurement selection are separate: setup preserves existing benchmark settings, and a run uses the settings file unless overridden. Additional zlib and lzma parameter variants bring the core group to nine codec names. To select the entire core group, leave `codecs` empty and set `codec_set = core`.

Optional plugins are registered under `benchmark/compressors/`. Each plugin declares its category and supported data types in `package.json`; an unclassified plugin is optional. Selecting all codecs does not imply that every codec supports every stored format.

Runs read the Git-ignored `benchmark/settings.txt`. Setup creates it from [settings.example.txt](benchmark/settings.example.txt) when absent. The shipped example is a full experiment configuration: all compatible codecs, declared CPU/GPU routes, automatic GPU selection, and concurrent scheduling with 20 CPU workers. A basic CPU installation does not install all dependencies requested by that example. For CPU-only experiments, use the explicit quick-start flags or configure the following core selection:

```ini
[benchmark]
codecs = identity, gzip, zlib, bz2, lzma
codec_set = core
execution_device = cpu
```

An explicit `codecs` list overrides `codec_set` and can include optional names such as `lz4` or `zstd:3`. Use `python3 kvbench.py codecs` to list exact names. The command-line `--codecs` option overrides the settings file. Explicitly requested codecs require their dependencies and are not silently omitted by `skip_unavailable_codecs`.

Set `execution_device = declared` to use the CPU/GPU paths declared by each plugin. Compatible gzip and zlib CPU/GPU decoding paths share encoding; identity, bz2, and lzma retain CPU decoding. Different frame formats remain separate configurations. GPU decoding requires compatible CUDA PyTorch, codec dependencies, and an allocated GPU.

The full optional installation targets Linux x86-64 with CUDA 13:

```bash
python3 kvbench.py setup --optional
python3 kvbench.py run --settings benchmark/settings.optional.local.txt --output benchmark/output/optional_full
```

Create the optional settings file from the example and select the required codecs. For the complete group, leave `codecs` empty and set `codec_set = all`. Set `CUDA_VISIBLE_DEVICES` to allocated GPU UUIDs. Missing dependencies are errors unless group selection explicitly enables `skip_unavailable_codecs`, which records the omission reason.

## Input data and pages

Inputs live in `benchmark/input/`. Dataset sections declare tensor axes. KV mode slices layer/batch and token ranges while preserving complete K/V, head, and feature dimensions; tail pages use their actual lengths. Page sizes depend on tensor shape: a 256-token Qwen BF16 page can be 1 MiB, while a 128-token DeepSeek shared-latent page can be 128 KiB. Flat mode provides a generic byte-block baseline.

BF16 tensors reconstructed from quantized data must retain provenance and must not be described as original, pre-quantization BF16 captures.

## Measurement and resume

Codec throughput excludes initialization, calibration, warmup, transfers, and verification. Page throughput separately accounts for preparation, framing, and transfers. CPU timing uses API call boundaries; GPU timing uses CUDA events on the execution stream. SplitZip freezes a codebook after first-page calibration and decodes batches together. Small-page measurements should not be directly compared with large GPU-resident block measurements.

Compatible CPU/GPU decoding paths share measurements and frames from the same encoding configuration. Different frame formats are separate configurations. Raw benchmark resume uses verified, fingerprint-matching `progress.jsonl` records rather than CSV rows. Changes to inputs, dependencies, source code, or hardware can invalidate fingerprints. AutoSelection has its own per-cell and per-round measurement rules.

## Output and maintenance

Raw result directories contain `result.csv`, `progress.jsonl`, and job metadata. Reports are standalone HTML files that embed their data, CSS, and JavaScript and can be opened offline. Templates live in `benchmark/templates/`.

```bash
python3 benchmark/html_report.py benchmark/output/raw/full --out benchmark/output
```

Current report pages are `benchmark/output/index.html` and `benchmark/output/heatmap.html`. Inputs, virtual environments, and machine-local settings are not published.

New codecs declare their API, devices, frame format, batching capabilities, and dependencies in their plugin directory. Compatible CPU decoding uses `decode_backends.json`; shared frame providers use `frame_provider.json`. The common runner handles selection, scheduling, timing, and verification.

## BF16 and scaled FP8 inputs

Settings can include two BF16 datasets and four FP8 E4M3FN/E5M2 datasets. Each dataset supports `dtype = auto` or an explicit `bf16`, `fp8_e4m3fn`, or `fp8_e5m2` declaration that must match the stored tensor.

Scaled FP8 inputs contain a `data` tensor and FP32 `scale`. Top-level `scale` and DeepSeek's `quantization.scale` are supported, with per-vector scaling along the last dimension. KV pages slice data and scales together. Page payloads contain data bytes followed by scale bytes; offsets, sizes, shapes, and quantization provenance are recorded in job manifests and resume logs.

A 128-token DeepSeek FP8 page can contain 64 KiB of data plus 512 B of scales; a 256-token Qwen FP8 page can contain 512 KiB of data plus 16 KiB of scales. Tail pages retain their actual token counts. Flat mode chunks the complete data byte stream followed by the scale byte stream.

Compression ratios and throughput denominators include both data and scales, and byte-exact verification covers both. Quantization error metadata is recorded separately. The four current FP8 inputs are requantized from BF16 and marked `requantized_bf16`; earlier source conversions remain in their provenance chain.

Each plugin's `benchmark_dtypes` declares supported page formats. SplitZip provides separate BF16 and FP8 GPU implementations. Unsupported combinations are filtered and recorded. Reports expose `storage_dtype`, `page_format`, `data_bytes`, `scale_bytes`, and `quantization_origin`; format and scale metadata participate in resume fingerprints. Use `--validate-only` for a short correctness check before a complete run.

## Installation management and layered caching

Install selected codecs with `python3 kvbench.py setup --codecs ...`. Plugin `install.json` manifests pin third-party versions. Use `codecs --status` to inspect installation status and `doctor` to check basic lossless correctness. Existing installations can be selected and validated through `setup --python` or `setup --external`. GPU checks require `doctor --gpu`.

When `environment.wsl_distribution` is configured, the Windows entry point uses that WSL environment. Updating project code does not automatically reinstall an existing CUDA environment.

Data, encoding, and decoding use layered fingerprints. Report-only or ordinary log changes do not trigger remeasurement; compatible encoding records and frames can be reused after decoder changes. The runner defaults to retaining frames when the key is absent, but the shipped experiment example sets `retain_frames = false` to reduce storage. Legacy fingerprints are not automatically migrated.

See [installation management](benchmark/compression_framework/INSTALLATION.md) and [measurement caching](benchmark/compression_framework/MEASUREMENT_CACHE.md).


## GPU batch configuration

`benchmark/settings.txt` controls encoding and decoding independently:

```ini
[benchmark]
encode_batch_blocks = max
decode_batch_blocks = max
max_batch_bytes = max
max_batch_memory_fraction = 0.5
```

Numeric batch sizes from 1 to 4096 request logical pages, without a fixed 64 MiB
encoder-frame cap. GPU encoding joins pages into independently decodable frames;
GPU decoding groups complete frames, so an indivisible frame can exceed a smaller
decode request. CPU APIs remain page-at-a-time, with optional CPU encoding threads.

`max` calibrates each codec and dataset within a conservative VRAM budget. With
`max_batch_bytes = max`, the raw-byte candidate budget is half the free VRAM
divided by an eightfold working-memory allowance. It finds a sampled capacity
limit, not the throughput optimum. Calibration, transfers and correctness checks
are excluded from codec timing. Actual selected sizes participate in layered
fingerprints and are recorded in logs, CSV and offline HTML. Heatmap cells show
regular and final-call sizes. Reports display throughput in decimal GB/s; CSV
fields ending in `_mib_s` retain MiB/s units.

A complete portable GPU configuration is available in
[settings.example.txt](benchmark/settings.example.txt). Install the selected
codecs through `setup`, then copy its dataset and batch sections into the managed
`settings.txt`; retain the environment selected by setup. Large SplitZip frames
validate each buffer against the expected output dimensions instead of the legacy
64 MiB segment cap.

## Automatic byte-aligned KV pages

The benchmark can choose equal full-page byte sizes across selected datasets of
one stored format, while retaining complete KV tokens and FP8 scales:

```ini
[benchmark]
LCM_BF16 = 32
LCM_FP8 = 1
```

Each value is a non-negative integer. Zero keeps the dataset's `page_tokens`;
a positive value multiplies the least common multiple of the participating
per-token byte counts. BF16, FP8 E4M3FN and FP8 E5M2 form separate alignment
groups; the two FP8 groups share the FP8 multiplier. Tail pages retain their
actual lengths. Enabled alignment requires KV layout. The saved legacy `LCM`
setting remains a fallback when a format-specific setting is absent.

For the supplied DeepSeek/Qwen data, BF16 token payloads are 1,024/4,096 bytes,
so multiplier 32 selects 128 KiB pages (128/32 tokens). FP8 token payloads,
including scales, are 516/2,112 bytes, so multiplier 1 selects 90,816-byte pages
(176/43 tokens), matching the current FP8 raw benchmark. These values depend on the selected tensors: selecting only
one dataset can change its group's least common multiple. Alignment is a
comparability rule, not an automatic throughput optimization.

Resolved `page_tokens` participates in the existing layered data fingerprint;
CSV and HTML report the resolved page bytes and actual measured batches.
Changing settings does not change an already-running process's saved experiment.


### Primary KV captures and source summaries

Native KV dictionaries can be selected with `native_kv = true` in a dataset section. DeepSeek window, compressed tiers and index become separate component datasets; Qwen shared scales are counted once. Standard extracted tensors support `request_row_offsets` to keep pages within request boundaries. Native layout implementations participate in measurement fingerprints.

Reports expose component and source views, actual batch sizes, byte-weighted throughput and cumulative elapsed time. Source aggregates require complete component coverage; validation-only rows do not qualify. Large single-frame nvCOMP decoding uses the single-array interface with preallocated output; multiple frames continue to use the batch interface. Codec installation manifests, adapters and fixed dependency versions remain managed by the existing setup mechanism.

### Raw tensor bundles

`layout = raw_bundle` combines heterogeneous tensor payloads into one byte-exact
input while retaining per-record provenance. The bundle uses
`kvcompbench.raw-bundle.v1`:

- `data` is a one-dimensional `torch.uint8` tensor containing the complete
  concatenated payload.
- `block_bytes` is the fixed raw page size.
- `records` is an ordered, contiguous, non-overlapping list with `id`, `offset`,
  `bytes`, original `dtype`, `shape`, source file and source hashes.
- Pages never cross record boundaries. Descriptors include record ID, record
  offset and page position for result traceability.

Create a bundle from a directory of tensor `.pt` files:

```bash
python3 scripts/build_raw_bundle.py \
  --input /path/to/ready/pt \
  --output /path/to/linear_states_bundle.pt \
  --block-bytes 1048576
```

Use repeatable relative `--include` and `--exclude` globs to build dtype-specific
bundles. For example:

```bash
python3 scripts/build_raw_bundle.py \
  --input /path/to/ready/pt \
  --output /path/to/linear_short_conv_bf16_bundle.pt \
  --block-bytes 1048576 \
  --include '**/state_0_short_conv.pt'
```

Select it in settings with the same page size:

```ini
[benchmark_datasets]
linear_states_bundle.pt = 1048576

[dataset:linear_states_bundle.pt]
layout = raw_bundle
```

Raw bundles are intended for byte-oriented raw codec benchmarks. The loader
marks them as `raw_only`, so token-axis preprocessing and non-byte codec routes
are not applied. Bundling changes compression context: a result from one
aggregate stream must not be presented as the same experiment as independently
compressed records.

## Adaptive preprocessing selection

`python3 kvbench.py autoselect --baseline benchmark/output/raw/full --gpu GPU-UUID`
uses the managed codec environment and validates results against the raw input
hashes, page geometry, codec parameters, batch/thread policies, and timing rules.
Preprocessing and inverse-preprocessing costs are included in adaptive results. It
keeps model, dtype and execution-path tables separate. Stage A measures all
17 reversible preprocessing configurations against all available codecs on small
slices; stages B and C adaptively validate promising full-slice combinations. CPU and GPU tables can run simultaneously, controlled by the unified settings. Existing raw
benchmark entry points remain independent.

The shipped AutoSelection settings select BF16. FP8 requires explicit dataset selection and a separate `auto_output` such as `benchmark/output/auto/fp8`. Output directory names do not select precision.

`round_mode = new` starts a fresh adaptive round. Compatible small-slice history may be reused for stage A; historical full-slice results are prediction priors, and selected B/C cells are measured in the new round. `round_mode = resume` continues the active round and retains its completed cells and stopping state. Raw benchmark resume and AutoSelection round reuse follow different rules. Input changes require a matching new raw baseline and experiment tables.

See [AutoSelection usage and reuse rules](benchmark/autoselection/README.md).

## Unified experiment layout

Active settings live in `benchmark/settings.txt`. `[paths]` selects input, raw_output and auto_output; `[autoselection].baseline` explicitly binds the raw experiment. Relative paths resolve from the project root. Run raw benchmarks with `python3 kvbench.py run` and adaptive experiments with `python3 kvbench.py autoselect`. `--plan` previews the latter without measurements.

Code is split between `benchmark/autoselection` and shared `benchmark/compression_framework`. Raw results live in `benchmark/output/raw/full`; original AutoSelection measurements remain in `benchmark/output/auto/bf16` and `benchmark/output/auto/fp8`, with their combined report data in `benchmark/output/auto/full`.


Fixed LC and LC Search plugins use the shared codec framework. Third-party codec implementations are installed from pinned manifests rather than stored in the repository. See [installation and release checks](benchmark/compression_framework/INSTALLATION.md#source-publication-and-server-layout).


## Report website data source

The online report describes the current raw benchmark and combined BF16/FP8 AutoSelection results. Historical research articles use earlier inputs and measurement conventions and are retained under `history/`; they are not included in the current website.

The website is generated from `benchmark/output/raw/full` and `benchmark/output/auto/full/run` (BF16 fallback when absent), using the current `benchmark/templates/` and `benchmark/autoselection/report_template.html`. The build regenerates `output/index.html` and `output/heatmap.html` before copying them into the two-page website.

```bash
python3 scripts/build_report_site.py --output _site
```

Input result CSVs, tables and SQLite measurements are unchanged. Baseline and preprocessing compatibility are checked before rendering. On a repository configured for GitHub Actions Pages publishing, pushing changes to `benchmark/output/` or the watched report sources on `KVCompBench-lossless` triggers the report workflow. A successful build and deployment update that repository's website. Changes kept only on a local machine or server do not publish. `main` contains the project overview; it is not the report-data branch.


Create the combined display dataset with `python3 scripts/merge_autoselection.py`. It copies completed BF16 and FP8 tables into `benchmark/output/auto/full/run`, retaining both source directories. Generate its report with `python3 benchmark/autoselection/report.py --baseline benchmark/output/raw/full --run-dir benchmark/output/auto/full/run --out benchmark/output`. Website builds prefer this combined snapshot when present, otherwise they use BF16. Benchmark output is HTML-only.

The combined directory is an independent copy, not a live view or a measurement-resume directory. Updating `auto/bf16` or `auto/fp8` alone does not refresh an existing `auto/full`. Prepare a refreshed combined copy before publishing updated results. The merge helper requires completed source rounds, verifies checksums and SQLite integrity, and refuses an existing destination; use `--output` with a new destination when preparing a replacement. The website build requires an empty site-output directory, and rendering rejects incompatible baseline or preprocessing identities.

## License

KVCompBench is released under the [BSD 3-Clause License](LICENSE).
