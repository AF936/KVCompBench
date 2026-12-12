# GPU Codec BF16 benchmark (2026-11-17)

RTX 5090; KV-aware paging; single-threaded CPU encoding; up to 256 pages per GPU batch. The two complete datasets cover 20 GPU configurations, with compatible CPU-decode results retained as well. Every page passed lossless verification.

DeepSeek: shape `[43,15095,512]`, 128 tokens per page, 128 KiB per page; the final partial tail is retained per layer. This BF16 input was dequantized from native FP8 data. Lossless verification covers the stored BF16 bytes and does not claim recovery of the pre-quantization data.

Qwen: shape `[16,2,1,4,8192,256]`, 256 tokens per page, 1 MiB per page, retaining complete logical K/V pages.

Compression ratio is original bytes divided by the complete compressed frame size. Encode throughput is reported in MiB/s, and GPU decode throughput in GiB/s (1 GiB = 1024 MiB). Codec-call timing excludes initialization, pre-calibration, warm-up, device transfers, framing, and verification; required allocations and processing inside the call remain included. Page throughput additionally includes preparation, framing, and transfer overhead.

GPU codec throughput uses CUDA Events on the actual execution stream around the codec API call. It may still include allocations and submission gaps inside the call and is not a pure kernel peak. Page throughput excludes input-file I/O, KV page construction, frame-cache writes, and outer byte comparison, and is not full deployment-path throughput.

Each codec traverses the complete dataset once. Each page and batch shape is warmed up before timing is aggregated. The values are not averages over independent repeated runs or hardware peaks. Compatible CPU/GPU decoding shares the same encoded frame and encode measurement. SplitZip calibrates with only the first page of each dataset, and that calibration is excluded from codec timing.

Runtime dependencies are recorded in `environment.json`. Start and end times use UTC; add eight hours for Asia/Shanghai.

Measured code commit: `6ed12686722f79efd76e837527fd4b38141aff9f`. A total of 111,720 GPU-verified pages were measured; including compatible CPU decoding, 167,580 checks were performed.

## deepseek_bf16

| Codec | Path | Compression ratio | Encode MiB/s | GPU decode GiB/s | Page decode GiB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| splitzip | GPU-GPU | 1.323× | 753.60 | 209.317 | 0.693 |
| nvcomp-ans | GPU-GPU | 1.581× | 1595.39 | 17.517 | 1.422 |
| nvcomp-bitcomp | GPU-GPU | 1.175× | 1438.18 | 14.979 | 1.040 |
| nvcomp-cascaded | GPU-GPU | 0.999× | 101.63 | 11.470 | 0.483 |
| nvcomp-lz4 | GPU-GPU | 1.045× | 40.39 | 10.930 | 1.025 |
| nvcomp-snappy | GPU-GPU | 1.075× | 31.44 | 10.293 | 0.712 |
| nvcomp-gdeflate | GPU-GPU | 1.642× | 26.69 | 7.823 | 0.796 |
| nvcomp-zstd | GPU-GPU | 1.658× | 20.84 | 6.092 | 0.774 |
| nvcomp-gzip | GPU-GPU | 1.646× | 49.35 | 4.535 | 0.858 |
| nvcomp-deflate | GPU-GPU | 1.650× | 26.04 | 4.390 | 0.596 |
| snappy | CPU-GPU | 1.105× | 198.92 | 23.893 | 0.887 |
| lz4 | CPU-GPU | 1.041× | 402.96 | 15.952 | 0.909 |
| zstd:3 | CPU-GPU | 1.703× | 119.33 | 6.876 | 0.915 |
| zstd:9 | CPU-GPU | 1.761× | 28.19 | 6.159 | 0.897 |
| openzl | CPU-GPU | 1.761× | 43.85 | 6.114 | 0.526 |
| zstd:1 | CPU-GPU | 1.666× | 576.30 | 4.560 | 0.953 |
| gzip | CPU-GPU | 1.701× | 2.10 | 2.048 | 0.470 |
| zlib:6 | CPU-GPU | 1.691× | 3.94 | 2.013 | 0.511 |
| zlib | CPU-GPU | 1.691× | 3.66 | 1.998 | 0.502 |
| zlib:1 | CPU-GPU | 1.605× | 27.77 | 1.705 | 0.625 |

## qwen_bf16

| Codec | Path | Compression ratio | Encode MiB/s | GPU decode GiB/s | Page decode GiB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| splitzip | GPU-GPU | 1.298× | 4542.64 | 428.787 | 0.728 |
| nvcomp-ans | GPU-GPU | 1.226× | 10818.00 | 109.935 | 1.977 |
| nvcomp-bitcomp | GPU-GPU | 0.998× | 10666.00 | 107.303 | 1.663 |
| nvcomp-snappy | GPU-GPU | 0.994× | 837.96 | 94.086 | 1.819 |
| nvcomp-lz4 | GPU-GPU | 1.006× | 502.71 | 84.513 | 1.204 |
| nvcomp-cascaded | GPU-GPU | 1.000× | 808.34 | 72.670 | 1.655 |
| nvcomp-gdeflate | GPU-GPU | 1.272× | 291.22 | 64.730 | 1.704 |
| nvcomp-zstd | GPU-GPU | 1.290× | 242.21 | 26.411 | 1.866 |
| nvcomp-deflate | GPU-GPU | 1.277× | 274.33 | 16.622 | 1.815 |
| nvcomp-gzip | GPU-GPU | 1.273× | 519.70 | 16.447 | 1.825 |
| snappy | CPU-GPU | 1.000× | 2916.09 | 95.111 | 0.782 |
| zstd:1 | CPU-GPU | 1.284× | 522.82 | 27.756 | 0.461 |
| zstd:3 | CPU-GPU | 1.290× | 318.59 | 24.507 | 0.565 |
| zstd:9 | CPU-GPU | 1.296× | 115.83 | 24.076 | 0.618 |
| openzl | CPU-GPU | 1.296× | 130.69 | 23.642 | 0.441 |
| lz4 | CPU-GPU | 0.997× | 2523.01 | 21.151 | 0.619 |
| zlib:1 | CPU-GPU | 1.245× | 23.80 | 1.702 | 0.460 |
| gzip | CPU-GPU | 1.262× | 10.50 | 1.689 | 0.350 |
| zlib | CPU-GPU | 1.262× | 10.77 | 1.689 | 0.483 |
| zlib:6 | CPU-GPU | 1.262× | 9.95 | 1.687 | 0.412 |

## Files

- `gpu_results.csv`: complete metrics for the 40 GPU paths.
- `result.csv`: all 60 results, including 20 compatible CPU-decode results.
- `heatmap.html`: standalone filterable HTML report.
- `input_manifest.json`: input SHA-256 values and configuration list.
- `run_metadata.json`: start/end times, hardware state, and thread parameters, with machine-specific GPU UUIDs omitted.
- `environment.json`: resolved software versions, input layouts, and installation-manifest checksums.
- `settings.example.txt`: portable test configuration using the framework-managed CUDA 13 environment.
- `sha256.json`: SHA-256 values for files published in this directory.

## Publication and reproduction

Measurements ran from 22:32:22 to 23:12:26 Asia/Shanghai on 2026-11-17. The measurement code is pinned to commit `6ed12686722f79efd76e837527fd4b38141aff9f`; this snapshot does not attribute the measurements to later code changes. Exact reproduction should retain the configuration in this directory and use the recorded measurement commit and dependency versions.

`settings.example.txt` records the algorithm list, layout, thread counts, and batch parameters, replacing the server-specific interpreter path with the managed `linux-x86_64-managed-cuda13` environment. Assign `CUDA_VISIBLE_DEVICES` explicitly and retain the thread environment recorded in `run_metadata.json`. Input SHA-256 values are listed in `input_manifest.json`.

Numeric CSV files and HTML/PNG reports remain unchanged measurement artifacts. Input tensors, virtual environments, GPU UUIDs, private paths, and detailed run logs are not included in this snapshot. Existing classic-BF16 results remain separate.
