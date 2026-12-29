# LoomKV BF16 — unofficial reproduction

This is an independent implementation of the two-level BF16 high-byte coding idea in LoomKV (arXiv:2611.32954v1, sections IV and V). It uses no official source code and is not an official TileStream implementation or wire format. Benchmark name: `loomkv-repro-bf16` (unofficial reproduction).

Implemented: exact preservation of BF16 low bytes; seven primary and seven secondary high-byte values with 3-bit escapes at each level; raw rare-byte escapes; 256-scalar tiles; eight-tile grouped indexes with two 32-bit bases and seven packed 16+16-bit relative offsets; raw fallback; arbitrary partial tiles; independent CPU reference encoder/decoder and Triton GPU encoder/batched decoder. All input bit patterns, including NaNs, infinities, signed zero and subnormals, are handled as bytes.

Scope differences from the paper:

- A single GLOBAL static codebook is used. The supplied generic fallback is independently chosen and is not the paper's unpublished fallback values. There is no implicit calibration on benchmark pages. Optional calibrate.py fits one global book from a separately supplied BF16 tensor; it does not reproduce per-layer/K/V/head model calibration.
- The custom self-describing 96-byte header embeds the 16-byte lookup book and its SHA-256 digest. Low, primary, secondary, rare and index streams are four-byte aligned; secondary symbols are padded to groups of eight separately in each tile. Headers, padding, book and indexes are included in compressed byte counts. Raw fallback occupies raw size plus this header; unlike the serving system's externally described raw objects, it is not guaranteed to fit within raw size.
- Triton vector/prefix-scan/atomic-packing kernels implement the code. They do not implement the paper's warp-PRMT optimization, direct scattered vLLM page writes, fused decode-attention, TileStream whole-model record layout, FragPack, tier management or asynchronous length-readback pipeline. Prefix sums use PyTorch GPU operations. All required GPU buffer zeroing is inside encode timing.
- The benchmark receives a contiguous page/frame buffer. Output is reconstructed into a preallocated contiguous buffer and split into frame views. GPU throughput here cannot be presented as the paper's paged-decompression or serving throughput.
- BF16 only. E4M3 and E5M2 are explicitly unsupported. DeepSeek latent vectors are accepted as generic BF16 bytes; this is not a validation of the paper's MLA serving integration.

GPU benchmark follows the framework's prepare/call/finish timing boundaries. Input upload, validated parsing, output allocation and host framing are outside codec CUDA-event timing and included in the corresponding end-to-end page timing. Count, prefix sum, compaction, index generation and required zeroing are inside GPU encode timing. GPU decode processes all supplied frames in one tile-grid launch. GPU-to-CPU compatible decoding uses the Python reference. Report both codec and page rates; this implementation is a correctness-oriented baseline, not an optimized performance reproduction.

The codec uses the existing manifest installer and diagnostic system. CPU reference requires only Python; GPU route uses the existing managed CUDA13/PyTorch 2.9.1 profile and Triton 3.5.1. No third-party source tree is bundled or downloaded by this codec. Source and codebook changes are included in the existing codec-local measurement fingerprints.

Calibration is optional. Prepare a calibration-only BF16 tensor file separate from evaluation inputs, run `calibrate.py --input calibration.pt --tensor-key data --output calibrated-codebook.py`, and review its recorded input hash. Using that reviewed file as codebook.py changes measurement identity. The runtime book lives in codebook.py so semantic fingerprints include its values and calibration provenance; codebook.json records only initial fallback metadata. Do not fit it on measured test pages or mix results from different codebooks without labeling the protocol.

CPU reference tests: `python -B test_reference.py` in this directory. GPU validation additionally checks GPU/CPU frame equality, cross-decodes, all BF16 bit patterns, both escape levels, raw fallback, grouped-index boundaries and partial frames before integration with the benchmark runner.

Paper: https://arxiv.org/abs/2611.32954
