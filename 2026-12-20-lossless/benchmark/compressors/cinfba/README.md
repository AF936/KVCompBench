# cinfba (c∞ba) codec for KVCompBench

`cinfba` is a lossless BF16 codec with a GPU encoder and GPU decoder, both
implemented in Triton. It integrates the c∞ba bitstream from the local
`../lossless_gemm/cinfba_sf` experiments. The original gfx1200 fused-GEMM kernel
is not part of this package; the KVCompBench adapter materialises row-major BF16
bytes so the codec can be measured on its own.

The previous host C++ encoder and its native build have been removed. The
benchmark route is `GPU-GPU`; the only CPU-side codec function kept is a
reference v2 decoder used by diagnostics and tests.

## Files

| File | Purpose |
|---|---|
| `codec.json` | KVCompBench codec declaration (`cinfba`, BF16, GPU). |
| `install.json` | Python/Triton dependency manifest; no native build. |
| `benchmark.json` | GPU-GPU benchmark route. |
| `api.py` | Plugin guard with GPU-only encoding and the reference v2 CPU decoder. |
| `container_v2.py` | Batch/page container parser, builder and reference CPU decoder. |
| `kernels.py` | Triton encoder, v2 row decoder, escape patch and chunk-copy kernels. |
| `benchmark_backend.py` | GPU batch encode/decode runtime for KVCompBench. |

## Container

All pages are little-endian. A batch begins with a 64-byte header (magic
`CINFBA0B`): version, page count, total raw byte count, page-container byte
count and global escape count. Page containers follow, then the global escape
table: `escape_count` little-endian u32 byte offsets into the batch raw image,
followed by `escape_count` raw 16-byte records.

Each page has a 64-byte header (magic `CINFBA02`): version, flags, `k_steps`,
row count, original byte count, tail byte count, payload byte count and centres
byte count. The `RAW` flag marks a page stored verbatim. A compressed page has
`N = 64` rows and `R = 2 * k_steps` records per row. Its payload is
`64 * R` row-major 12-byte records (8 low bytes plus four code bytes), followed
by 64 centre bytes and an optional verbatim tail. Bytes after the last complete
16-column block form the tail.

The encoder forms each record's exact feasible `H` interval (including the
sign-edge bump), estimates the row's mean interval centre, and scores an
8-value window around that estimate with a coverage histogram. On both official
BF16 datasets the optimum lies inside this window and the result matches the
full 0..120 reference search. Records outside the chosen interval are tagged
`0xFFFFFFFF` and placed in the global escape sidecar; the decoder masks their
hot stores and installs them with a separate patch launch. If the
compressed page plus its escapes is not smaller than the raw page, the host
frame builder emits that page as `RAW` and removes its escapes from the batch
list. An internal page shorter than one `N=64, K=16` block is always raw. The
v2 container supports at most `R = 128` compressed records per row; the encoder
repaginates each joined raw batch into its own 131072-byte internal pages (the
final page may be shorter), which is exactly `R = 128` for a full page. The
benchmark's dataset page boundaries are not preserved inside the container;
`lcm_bf16` only controls how the benchmark groups dataset pages into batches.

## GPU paths

Encoding uses one one-warp Triton program per page row. `prepare_encode`
repaginates the joined batch, uploads the raw bytes, allocates
payload/centre/tail/escape buffers and prepares integer metadata. The timed
kernel loads a row, chooses `H`, packs the row's 12-byte
records, copies its tail, and appends escaped records with a masked relaxed
global atomic. `finish_encode` reads the counter and buffers, performs the RAW
fallback filter, and assembles the batch frame. Upload and frame assembly are
outside the GPU encode event.

Decoding is one row-program-per-page launch for the hot records, using aligned
four-word stores, plus a flat escape patch with vectorized 16-byte stores and a
chunk copy for tails and RAW pages. Output page segments are 16-byte aligned
before the vector stores. The
benchmark runtime only advertises the GPU-GPU mode; no CPU encoder is available
through `api.compress`.

## Environment

The package needs NumPy and a CUDA PyTorch/Triton environment. The final
measurements below used the repository's managed GPU profile on an RTX 5090
(driver 610.57.04) with Python 3.10.12, PyTorch 2.9.1+cu130, Triton 3.5.1 and
NumPy 2.2.6. Earlier kernel and container development on an RTX 4070 Ti SUPER
used a different local interpreter and is not the source of the numbers below.

```bash
# Managed profile used for the measurement.
python3 kvbench.py setup --codecs cinfba --device cuda13
```

Triton's CUDA driver JIT-compiles a small launcher on first use, so the host
also needs a C compiler and the Python development headers (for example the
`python3-dev` package on Ubuntu 22.04).

## Validation

Full lossless validation on the official inputs. The codec repaginates each
joined batch into its own 131072-byte pages; dataset request-tail pages are
part of the raw stream and round-trip, but are not separate container pages:

| Input | Dataset pages | Raw bytes | Compressed bytes | Ratio |
|---|---:|---:|---:|---:|
| `common_deepseek_bf16.pt` | 2,752 | 323,855,360 | 246,989,376 | 1.31121 |
| `common_qwen_bf16.pt` | 15,360 | 1,996,488,704 | 1,519,496,160 | 1.31391 |

The codec's internal page counts are 2,471 for DeepSeek and 15,233 for Qwen
with the benchmark's 8,192 + 7,168 page batches (15,232 as one joined stream);
the table reports the benchmark's dataset-page counts. All raw bytes
round-trip byte-for-byte through the GPU encoder and GPU decoder. The
reference CPU decoder is cross-checked on mixed compressed/RAW/tail batches by
the unit tests. The pinned environment also passed the six codec unit tests
(`python -m unittest discover -s tests -p test_cinfba.py -v`) and
`kvbench.py doctor --codecs cinfba --gpu`.

Measured on the RTX 5090 (single-shot benchmark events):

- Qwen full dataset: GPU encode event 2.62 ms over 1.996 GB raw
  (763 GB/s raw); GPU decode event 2.90 ms (689 GB/s raw, or 1.21 TB/s
  including the 1.52 GB compressed input).
- DeepSeek full dataset: GPU encode event 0.51 ms over 323.9 MB raw
  (630 GB/s raw); GPU decode event 0.51 ms (634 GB/s raw, or 1.12 TB/s
  including the 247 MB compressed input).
- The benchmark's 50/50 harmonic throughput is 724 GB/s (Qwen) and 632 GB/s
  (DeepSeek).

Single-shot benchmark events include per-call launch latency and start from
cold output buffers. In sustained back-to-back kernel runs, the optimized
Qwen encode (8,192 dataset pages, 1.065 GB raw) takes 1.22 ms; a memory-only
version of the same packing path takes 1.20 ms. Counting the raw and compressed
payload, the sustained encode moves about 1.53 TB/s, essentially the 1.53 TB/s
measured by a 1 GiB device-to-device copy (nominal HBM bandwidth 1.79 TB/s).
The sustained decode hot kernel moves about 1.41 TB/s and the full decode,
including the vectorized escape patch, about 1.32 TB/s. DeepSeek's sustained
full-call encode and decode rates are about 1.51 TB/s and 1.44 TB/s. The
single-shot rates above are therefore lower than the steady-state kernel
bandwidth.

The host frame upload/assembly is outside the encode event, and host frame
parsing and output copies are outside the decode event. Page-level times are
dominated by that host work: the final 5090 run measured about 0.33 s encode and
0.52 s decode for the 324 MB DeepSeek frame, and about 1.20 s encode and 2.68 s
decode for the 2.0 GB Qwen dataset. These host-dominated times vary with
host/IO load and do not measure the GPU kernel improvement.

## Limitations

- Only BF16 input is accepted.
- Encoding is GPU-only. `api.compress` intentionally raises
  `NotImplementedError`; there is no host fallback encoder.
- The benchmark runtime is GPU-GPU only. `api.decompress` is a reference CPU
  decoder for diagnostics and tests, not a performance path.
- The v2 container supports at most `R = 128` records per row. The encoder
  repaginates each joined batch into 131072-byte internal pages, so the
  benchmark's dataset page size does not constrain the codec; `lcm_bf16` only
  aligns dataset pages for benchmark grouping and batching.
- The H search scores an 8-value window around the row mean. If the true
  optimum lies outside that window, the codec remains lossless through escapes
  but may compress less; both official BF16 datasets keep every optimum inside
  the window.
- The Triton kernels were validated on the RTX 5090 with the pinned PyTorch
  2.9.1+cu130 / Triton 3.5.1 environment.
- The encoder is not a fused-GEMM decode experiment; it materialises row-major
  BF16 bytes.
