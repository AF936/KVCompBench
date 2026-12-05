# FP8 KV token-page sweep

Measurement date: 5 December 2026. Full-input CPU Zstd-3 measurements on the published common-primary FP8 dataset.

## Measurement contract

Four FP8 files cover all 64 Qwen layers and all 43 DeepSeek layers. Each layer is paged within each of eight requests; no page crosses a request or layer boundary. Qwen K and V are grouped in the stored C-order layout. DeepSeek uses the shared latent once. Tail pages contain only their actual valid tokens.

These published FP8 tensors were regenerated from BF16 captures, not captured from native FP8 serving. Compression restores the stored FP8 representation exactly; it does not reverse the original BF16-to-FP8 quantization error. The payload-only accounting omits scales and is therefore a component comparison, not a complete usable quantized cache archive.

Pages contain 4, 8, 16, 32, 64, 128 or 256 tokens. Each page starts a new Zstd-3 frame, with one compressor thread and no learned dictionary. Every compressed page was decompressed and compared byte for byte. Source file and tensor SHA-256 values were checked against the published manifest.

- **Payload-only:** numerator is FP8 data bytes; denominator is compressed FP8 data plus 40 bytes per frame. This matches the older figure’s stated charging convention, using new captures and full layer coverage.
- **Scaled record:** numerator includes FP8 data and FP32 scale bytes; each page serializes its data followed by its scales, then compresses that combined byte string. The denominator adds the same 40 bytes per frame.

Neither denominator includes the PT file container, global descriptors or a production archive implementation. The 40-byte index is a charged convention, not a serialized runnable index. These are not the full-archive measurements from the earlier presentation. No GPU, transfer, local-access latency or serving-throughput claim is made.

## Results

### Payload-only accounting

| Dataset | 16 tokens | 64 tokens | 256 tokens | Additional savings, 16→256 |
| --- | ---: | ---: | ---: | ---: |
| Qwen E4M3FN | 1.1643× | 1.1677× | 1.1944× | 2.166 percentage points |
| Qwen E5M2 | 1.3617× | 1.3670× | 1.4028× | 2.148 percentage points |
| DeepSeek E4M3FN | 1.1810× | 1.1944× | 1.1968× | 1.118 percentage points |
| DeepSeek E5M2 | 1.3851× | 1.4038× | 1.4095× | 1.250 percentage points |

![Payload-only accounting](payload_only.png)

### Scaled-record accounting

| Dataset | 16 tokens | 64 tokens | 256 tokens | Additional savings, 16→256 |
| --- | ---: | ---: | ---: | ---: |
| Qwen E4M3FN | 1.1512× | 1.1805× | 1.2042× | 3.819 percentage points |
| Qwen E5M2 | 1.3229× | 1.3759× | 1.4081× | 4.571 percentage points |
| DeepSeek E4M3FN | 1.1765× | 1.1897× | 1.1988× | 1.583 percentage points |
| DeepSeek E5M2 | 1.3732× | 1.3896× | 1.4086× | 1.831 percentage points |

![Scaled-record accounting](scaled_record.png)

## Interpretation

The payload-only endpoint comparisons below separate the effect of charged index bytes from the change in compressed stream bytes. The latter includes Zstd frame headers, coding decisions and byte-context effects; it is not a pure measure of entropy improvement.

- **Qwen E4M3FN:** 16→256 tokens adds 2.166 percentage points of original-byte savings; 64→256 adds 1.915 points.
- **Qwen E5M2:** 16→256 tokens adds 2.148 percentage points of original-byte savings; 64→256 adds 1.867 points.
- **DeepSeek E4M3FN:** 16→256 tokens adds 1.118 percentage points of original-byte savings; 64→256 adds 0.167 points.
- **DeepSeek E5M2:** 16→256 tokens adds 1.250 percentage points of original-byte savings; 64→256 adds 0.287 points.

The curves need not be smooth. For each dataset the largest adjacent step in this measured grid is:

- Qwen E4M3FN: 64→128 tokens, 1.642 percentage points.
- Qwen E5M2: 64→128 tokens, 1.520 percentage points.
- DeepSeek E4M3FN: 4→8 tokens, 2.903 percentage points.
- DeepSeek E5M2: 4→8 tokens, 2.675 percentage points.

Serialization changes, page boundaries, short tails and codec decisions can change where the gains appear. This experiment does not isolate the internal Zstd mechanism behind each discontinuity; no smoothed or interpolated measurements are substituted for the recorded points.

| Dataset, 16→256 tokens | Index-byte contribution | Compressed-stream contribution |
| --- | ---: | ---: |
| Qwen E4M3FN | 0.115 percentage points | 2.051 percentage points |
| Qwen E5M2 | 0.115 percentage points | 2.033 percentage points |
| DeepSeek E4M3FN | 0.459 percentage points | 0.659 percentage points |
| DeepSeek E5M2 | 0.459 percentage points | 0.792 percentage points |

The scale-inclusive and payload-only ratios have different numerators. Their ratio difference is not by itself the cost of storing scales. For a common scale-inclusive denominator, the next table compares storing scales uncompressed alongside compressed payload against compressing the combined data-plus-scale page. Both alternatives charge the same 40 bytes per page.

| Dataset, 256-token pages | Payload compressed + raw scales | Combined data + scales compressed | Difference |
| --- | ---: | ---: | ---: |
| Qwen E4M3FN | 866,950,252 B | 854,884,809 B | +12,065,443 B |
| Qwen E5M2 | 742,816,490 B | 731,091,387 B | +11,725,103 B |
| DeepSeek E4M3FN | 136,569,133 B | 136,128,670 B | +440,463 B |
| DeepSeek E5M2 | 116,149,593 B | 115,855,969 B | +293,624 B |

A negative difference means the combined serialization is larger. This comparison changes serialization as well as scale coding and does not isolate scale entropy.

A larger compression page is not automatically the best serving page. For one isolated token request, decoding an entire 256-token full page touches up to 16 times as many token records as a 16-token full page. This is a geometry bound, not measured latency, and does not include cache reuse or multi-page requests. Tail sizes and request boundaries matter.

These fresh measurements replace the need to extrapolate a page-size trend from the archived captures. Their absolute ratios must not be presented as a reproduction of the older study, because the captures, Qwen shape, request handling and DeepSeek coverage differ.

## Reproduction and evidence

The output contains `results.json` (environment, source hashes, byte totals and all 56 measurements), `results.csv`, `run_sweep.py`, a snapshot of `kv_pages.py`, the two PNG/SVG figures and this analysis. Compression is re-run only by `run_sweep.py`; `analyze.py` only reads measurements and draws figures.

Public input dataset: https://huggingface.co/datasets/AF936/KVCompBench-KV . This run identifies the exact local snapshot using the manifest hashes recorded in `results.json` rather than an unpinned moving dataset revision.

Use Python with PyTorch, NumPy, zstandard and Matplotlib installed:

```powershell
python run_sweep.py --input "X:\KVCompBench-input" --output "new-run" --pages-module "kv_pages.py"
python analyze.py "new-run"
```
