# Lossless Compression of Scaled FP8 KV Caches: What Actually Helps?

**Updated 4 December 2026 · RTX 5090 · Qwen and DeepSeek exports**

## From payload-only experiments to stored KV records

The original 9 November study used payload-only FP8, 256-token windows and a 40-byte indexing convention. The current benchmark includes quantized data and FP32 scales, recorded page geometry, and separate CPU-CPU, CPU-GPU and GPU-GPU routes. This revision replaces the old evidence with existing server results; no benchmarks were rerun.

FP8 records use the following identifiers:

- **Quantization origin:** `requantized_bf16`
- **Storage format:** `data+fp32-scale-v1`

Compression is lossless with respect to the stored quantized representation, including scales. BF16-to-FP8 quantization itself is not lossless; its error metrics remain separate.

## Page geometry and measurement contract

| Dataset | Tokens/page | Block bytes |
| --- | ---: | ---: |
| common_deepseek_bf16 | 128 | 131072 |
| common_deepseek_fp8_e4m3fn | 176 | 90816 |
| common_deepseek_fp8_e5m2 | 176 | 90816 |
| common_qwen_bf16 | 32 | 131072 |
| common_qwen_fp8_e4m3fn | 43 | 90816 |
| common_qwen_fp8_e5m2 | 43 | 90816 |

Block bytes describe the configured page contract; tail pages may be shorter. Some codec rows cover different byte totals, so each row retains its own coverage. Ratios divide source-summary raw bytes by compressed bytes, including scales for FP8. The historical 40-byte indexing charge is not added. Full serving metadata and transport costs are not inferred.

![Storage savings on scaled FP8](figures-current-20261204/scaled_fp8_savings.svg)

*Figure 1. CPU-GPU raw baselines include quantized data and FP32 scales. Negative savings mean expansion; these results use the current page contract, not the historical 256-token experiment.*

## Raw codec comparison: CPU encode, GPU decode

Only complete source-component rows are shown. Throughput uses the native **MiB/s** units. CPU encoding and GPU decoding describe recorded codec-call timing; GPU timing uses CUDA events. Component times are summed, not measured as an end-to-end KV retrieval operation.

| Dataset | Codec | Ratio | Saved | Encode MiB/s | Decode MiB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| common_deepseek_bf16 | lz4 | 1.0012× | 0.12% | 2,221.9 | 135,722.6 |
| common_deepseek_bf16 | snappy | 0.9998× | -0.02% | 2,602.7 | 224,634.4 |
| common_deepseek_bf16 | zstd:1 | 1.2824× | 22.02% | 720.7 | 42,560.6 |
| common_deepseek_bf16 | zstd:3 | 1.2832× | 22.07% | 526.1 | 38,915.6 |
| common_deepseek_bf16 | zstd:9 | 1.2833× | 22.08% | 135.6 | 34,698.7 |
| common_deepseek_fp8_e4m3fn | lz4 | 0.9964× | -0.36% | 2,319.4 | 94,161.2 |
| common_deepseek_fp8_e4m3fn | snappy | 0.9995× | -0.05% | 2,229.1 | 202,663.7 |
| common_deepseek_fp8_e4m3fn | zstd:1 | 1.1915× | 16.07% | 546.8 | 27,284.4 |
| common_deepseek_fp8_e4m3fn | zstd:3 | 1.1920× | 16.10% | 493.3 | 27,664.6 |
| common_deepseek_fp8_e4m3fn | zstd:9 | 1.1925× | 16.14% | 387.4 | 27,048.6 |
| common_deepseek_fp8_e5m2 | lz4 | 0.9970× | -0.30% | 2,147.6 | 90,791.6 |
| common_deepseek_fp8_e5m2 | snappy | 0.9995× | -0.05% | 2,196.3 | 191,168.7 |
| common_deepseek_fp8_e5m2 | zstd:1 | 1.3910× | 28.11% | 573.5 | 27,276.0 |
| common_deepseek_fp8_e5m2 | zstd:3 | 1.3921× | 28.17% | 503.3 | 26,839.3 |
| common_deepseek_fp8_e5m2 | zstd:9 | 1.3923× | 28.18% | 102.2 | 24,587.2 |
| common_qwen_bf16 | lz4 | 0.9970× | -0.30% | 2,837.4 | 210,078.8 |
| common_qwen_bf16 | snappy | 0.9998× | -0.02% | 2,437.6 | 413,556.3 |
| common_qwen_bf16 | zstd:1 | 1.2439× | 19.61% | 534.2 | 65,282.1 |
| common_qwen_bf16 | zstd:3 | 1.2440× | 19.61% | 516.0 | 62,751.5 |
| common_qwen_bf16 | zstd:9 | 1.2443× | 19.64% | 250.1 | 47,732.1 |
| common_qwen_fp8_e4m3fn | lz4 | 0.9978× | -0.22% | 1,530.5 | 204,519.0 |
| common_qwen_fp8_e4m3fn | snappy | 0.9996× | -0.04% | 1,065.9 | 330,707.0 |
| common_qwen_fp8_e4m3fn | zstd:1 | 1.1548× | 13.41% | 539.9 | 74,241.6 |
| common_qwen_fp8_e4m3fn | zstd:3 | 1.1550× | 13.42% | 478.2 | 74,190.8 |
| common_qwen_fp8_e4m3fn | zstd:9 | 1.1553× | 13.44% | 345.0 | 61,576.4 |
| common_qwen_fp8_e5m2 | lz4 | 0.9978× | -0.22% | 2,206.0 | 191,925.6 |
| common_qwen_fp8_e5m2 | snappy | 0.9996× | -0.04% | 2,151.1 | 340,329.5 |
| common_qwen_fp8_e5m2 | zstd:1 | 1.3242× | 24.48% | 521.1 | 74,402.6 |
| common_qwen_fp8_e5m2 | zstd:3 | 1.3245× | 24.50% | 511.1 | 73,186.1 |
| common_qwen_fp8_e5m2 | zstd:9 | 1.3315× | 24.90% | 156.8 | 54,462.8 |

LZ4 and Snappy slightly expand all four scaled-FP8 exports, despite fast GPU decoding. Negative savings indicate expansion. Zstd-3 compresses each export, but the best choice depends on encoding cost, decoding cost and storage savings.

Qwen E4M3FN now reaches about 1.155× with Zstd-3, versus the historical 1.354×. These are different datasets and measurement contracts; the difference cannot be attributed solely to scales or page size. Zstd-3 reaches about 1.324× on Qwen E5M2, 1.192× on DeepSeek E4M3FN and 1.392× on DeepSeek E5M2.

![Compression ratio versus encoding and decoding throughput](figures-current-20261204/scaled_fp8_tradeoff.svg)

*Figure 2. Circles show CPU encoding and triangles show GPU decoding for the same codec. Throughput is converted from MiB/s to GiB/s by dividing by 1024. The logarithmic x-axis spans both rates; lines pair results and do not represent a performance model.*

## Reversible transforms and AutoSelection

Stage A samples candidate codec/transform pairs; later stages measure selected full inputs. A completed round does not imply exhaustive full-input coverage. Historical full records are prediction priors, not current measurements.

The following table ranks available **current-round full cells by compression ratio** within each dataset/route. It is not a serving recommendation or a claim of optimality over unmeasured candidates. Encode/decode retain AutoSelection MiB/s units and its transform pipeline timing.

| Dataset | Route | Transform | Codec | Full ratio | Encode MiB/s | Decode MiB/s | Full cells |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| common_deepseek_bf16 | CPU-CPU | channel | zipnn | 1.4948× | 116.1 | 131.0 | 40 |
| common_qwen_bf16 | CPU-CPU | channel | zipnn | 1.4445× | 125.6 | 142.4 | 40 |
| common_deepseek_bf16 | CPU-GPU | channel-bitplanes | zlib | 1.4158× | 19.0 | 82.3 | 26 |
| common_qwen_bf16 | CPU-GPU | channel-bytesplit | zlib | 1.4197× | 11.3 | 333.2 | 47 |
| common_deepseek_bf16 | GPU-GPU | channel-xor-bitplanes | nvcomp-deflate | 1.3327× | 72.9 | 75.6 | 36 |
| common_qwen_bf16 | GPU-GPU | channel-bytesplit | nvcomp-zstd | 1.3604× | 620.1 | 325.0 | 41 |
| common_deepseek_fp8_e4m3fn | CPU-CPU | channel | zlib | 1.2004× | 26.5 | 117.9 | 67 |
| common_deepseek_fp8_e5m2 | CPU-CPU | channel | lzma | 1.4542× | 5.2 | 16.5 | 55 |
| common_qwen_fp8_e4m3fn | CPU-CPU | channel | lzma | 1.2315× | 5.5 | 14.6 | 48 |
| common_qwen_fp8_e5m2 | CPU-CPU | channel | lzma | 1.4311× | 5.1 | 16.2 | 45 |
| common_deepseek_fp8_e4m3fn | CPU-GPU | channel | zlib | 1.2004× | 26.3 | 1,370.4 | 34 |
| common_deepseek_fp8_e5m2 | CPU-GPU | channel | zstd:9 | 1.3930× | 61.5 | 1,560.4 | 28 |
| common_qwen_fp8_e4m3fn | CPU-GPU | bytesplit | zlib | 1.1941× | 28.4 | 3,218.8 | 27 |
| common_qwen_fp8_e5m2 | CPU-GPU | bytesplit | zlib | 1.3658× | 19.3 | 3,408.7 | 29 |
| common_deepseek_fp8_e4m3fn | GPU-GPU | channel | nvcomp-deflate | 1.2024× | 572.2 | 1,506.0 | 46 |
| common_deepseek_fp8_e5m2 | GPU-GPU | channel | nvcomp-deflate | 1.4068× | 576.9 | 1,517.4 | 46 |
| common_qwen_fp8_e4m3fn | GPU-GPU | bytesplit | nvcomp-deflate | 1.1743× | 1,850.3 | 3,930.4 | 43 |
| common_qwen_fp8_e5m2 | GPU-GPU | bytesplit | nvcomp-deflate | 1.3599× | 1,495.3 | 3,814.1 | 41 |

The snapshot includes 4,964 current-round small cells and 739 current-round full cells across 18 dataset/route tables. Cells are not independent requests or reruns.

The earlier blanket conclusion that extra transforms add little value is not retained. Effects depend on model, format, codec and route. To isolate a transform benefit, compare matched codecs, page contracts and timing scopes; comparing different codecs confounds the effect.

![Best measured full-input AutoSelection ratios by route](figures-current-20261204/scaled_fp8_autoselection.svg)

*Figure 3. Each bar is the highest compression ratio among available current-round full measurements. Bars can use different codecs and transforms; this is neither an exhaustive search nor a speed ranking.*

## Omissions and limitations

The [238 omission entries](omissions.json) are preserved alongside the article. LC Search page-contract mismatches and unsupported routes are missing measurements, not zero performance. Completed rounds may contain these gaps.

- The available exports do not establish generalization across independent production requests.
- GPU codec throughput excludes the complete storage/transfer/serving pipeline. No new H2D, RDMA, GDS or LMCache end-to-end speedup is claimed.
- The historical chunk-size, per-layer, transform and fetch figures are not used as current evidence. Their measurement contract has not been revalidated.
- AutoSelection full results cover selected candidates. Small samples and partial configuration aggregates are not exhaustive full-input comparisons.

## Evidence and reproducibility

The chart inputs and Matplotlib script are included in `figures-current-20261204/`. Raw source measurements and AutoSelection tables are tracked under `benchmark/output/raw/full/` and `benchmark/output/auto/`; the charts use the 4 December 2026 snapshot. Earlier research remains under `history/`. No new measurements were run for this article.

Current reports: [AutoSelection](../../benchmark/output/index.html) and [raw codecs](../../benchmark/output/heatmap.html). This article is published from the top-level `blog/` directory.
