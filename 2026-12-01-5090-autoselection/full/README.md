# RTX 5090 raw benchmark and BF16 AutoSelection

This snapshot contains 240 verified full-slice raw benchmark measurements across
six DeepSeek/Qwen BF16, E4M3FN and E5M2 datasets, plus 701 verified AutoSelection
measurements on the two BF16 datasets. The raw collection also includes the
separate GPU-CPU route exposed by the LoomKV reproduction. AutoSelection covers
CPU-CPU, CPU-GPU and GPU-GPU with independent tables for each model and route.

## Reports and records

- [Raw benchmark heatmap](heatmap.html), [CSV](result.csv) and [source aggregates](source-summary.csv).
- [Combined AutoSelection report](autoselection/report/index.html).
- [Detailed combined report](autoselection/report/index-detailed.html).
- [Input hashes and page metadata](input_manifest.json), [summary](summary.json) and [checksums](sha256.json).
- `workers/*/job_*.json`: the 240 raw job contracts used for compatibility checks.
- `autoselection/run/ROUTE/DATASET/`: lookup tables, SQLite checkpoints, per-cell
  identities, invalidation history, experiment metadata and reuse audits.

Download the HTML files to open the interactive offline reports. The `S` marker
identifies small-slice measurements. Displayed throughput is decimal GB/s; raw
CSV rate columns retain their original MiB/s units.

## AutoSelection coverage

| Route | Dataset | Small-slice cells | Full-slice cells | Successful |
| --- | --- | ---: | ---: | ---: |
| CPU-CPU | common_deepseek_bf16 | 85 | 32 | 117 |
| CPU-CPU | common_qwen_bf16 | 85 | 30 | 115 |
| CPU-GPU | common_deepseek_bf16 | 85 | 33 | 118 |
| CPU-GPU | common_qwen_bf16 | 85 | 28 | 113 |
| GPU-GPU | common_deepseek_bf16 | 85 | 28 | 113 |
| GPU-GPU | common_qwen_bf16 | 85 | 40 | 125 |

All 701 current cells passed lossless verification. Adaptive A/B/C scheduling is
not an exhaustive full-slice sweep of every codec/configuration pair. Earlier
failed or superseded cells remain in checkpoint audit history.

The three Qwen BF16 GPU-GPU SplitZip failures were remeasured after releasing
completed warmup buffers before timed batch preparation. Each replacement passed
two repeats on all 15,360 pages with both encode and decode batches of 15,360.
The raw codec backend, frame format and timed CUDA call remain unchanged. The
three replacement records are also stored as `repair-*.json` in the Qwen GPU table.
Their compression ratios are below one, so successful decoding does not imply a
useful compression improvement.

## Reproduction and reuse

`settings-run.ini` preserves the original run configuration, including its
machine-specific environment name and simultaneous scheduler settings. Select a
managed environment through `kvbench.py setup`, use the manifest-matching input
tensors, and adapt resource counts to the target machine before running. Inputs,
virtual environments, downloaded codec source trees, compiled artifacts,
compressed frames and the large raw progress journal are excluded.

Run AutoSelection with `python kvbench.py autoselect --baseline
benchmark/output/full --gpu GPU-UUID` after producing a compatible raw baseline.
For report regeneration, use the recorded Python environment: source contracts
include Python AST representations and checkpoints are machine-specific. Matching
cells are reused; changed contracts are archived and measured on demand. Changing
only raw numerical rates does not require recomputing compatible cells.

`measured_source_sha256.json` records the server source snapshot before publication
cleanup. The published source adds usage documentation and regression tests,
removes the one-off server retry launcher, and makes the max-batch example's
interpreter selection portable. Measurement implementations are preserved.
