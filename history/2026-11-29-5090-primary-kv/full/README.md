# Primary KV benchmark: RTX 5090

Complete full-slice run: 236 codec/path/dataset results, with every block losslessly verified. Inputs are six common primary-KV datasets extracted from DeepSeek V4 Flash and Qwen3-32B BF16 captures; E4M3FN and E5M2 variants are quantized from those BF16 tensors using per-vector FP32 scales. DeepSeek contains the window KV component; auxiliary components are excluded. Input tensor files are distributed separately; input_manifest.json records their hashes, shapes and quantization metrics.

BF16 uses LCM multiplier 32 (128 KiB nominal pages). FP8 uses multiplier 1 (90,816 bytes, including scales). Request boundaries can produce shorter pages. Encoding and decoding request max batches with a 0.5 free-memory fraction; result.csv and the HTML record actual selected batches. CPU codecs retain their supported call granularity.

Copy settings.example.txt to benchmark/settings.txt, place the manifest-matching tensors in benchmark/input, and use the existing full benchmark entry point. Managed codec installation remains available through kvbench.py setup; runtime environments, downloaded third-party sources, tensors and checkpoint/frame caches are excluded from this publication.

result.csv preserves the measured records. Rates in the HTML are GB/s; elapsed times are derived from raw bytes and measured rates. Source summaries require complete component coverage and aggregate bytes over elapsed time. measured_source_sha256.json records the server files used for this run; publication normalizes source line endings and retains newer repository documentation and dependency pins. Older result collections use different input captures and are not controlled page-size comparisons with this run.
