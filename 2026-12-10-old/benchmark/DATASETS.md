# Public KV datasets

The [KVCompBench-KV dataset](https://huggingface.co/datasets/AF936/KVCompBench-KV) provides six published inputs: Qwen3-32B and DeepSeek-V4-Flash primary KV tensors, each in BF16, scaled FP8 E4M3FN and scaled FP8 E5M2. The full release is approximately 4.71 GB. The three representations of each model share a capture source; they are not independent task scenarios.

The dataset card documents the SQuAD context-continuation capture, tensor layouts, request boundaries and known provenance gaps. Published FP8 tensors are requantized from the BF16 extraction and include FP32 scales. These are primary KV inputs, not complete native serving cache snapshots.

## Download

Python 3.10 or later is sufficient for data preparation. The download command uses the Python standard library and does not require PyTorch, Hugging Face login, codec installation, GPU access or a running benchmark environment. Run from the project root:

```bash
python3 kvbench.py data list
python3 kvbench.py data download
python3 kvbench.py data verify
```

On Windows, use `python` or `py -3`. The default destination is this checkout's `benchmark/input/`. Select an explicit destination with `--output`; this command does not change benchmark settings. If `[paths] input` points elsewhere, pass the same directory to `--output`.

Download just one representation to get started, retaining the full published file rather than changing its contents:

```bash
python3 kvbench.py data download --datasets common_deepseek_fp8_e4m3fn
python3 kvbench.py data verify --datasets common_deepseek_fp8_e4m3fn
```

This selection is approximately 163 MB. Dataset names may include `.pt`; comma-separated selections are supported. The manifest, data licence and dataset card are included with every selection. The dataset card is saved as `DATASET_README.md` and does not replace a local `README.md`.

## Integrity and existing inputs

`dataset_release.json` pins the Hugging Face commit and the byte size and SHA-256 of every downloaded file. Downloads retain flat filenames suitable for the benchmark even though tensors are hosted in the Hub's `KVCompBench-input/` subdirectory.

- Verified existing files are reused without a download.
- A mismatched existing file stops the operation. Use a different `--output`, or explicitly select `--force` if replacement is intended. The replacement is installed only after its checksum passes.
- Interrupted transfers retain `.part` files and attempt an HTTP range resume on the next invocation. Servers that ignore Range are handled by restarting the partial download.
- An invalid complete `.part` file must be moved aside before retrying; it is not silently discarded.
- `data verify` is offline and returns a nonzero exit status for missing or mismatched files. When only a subset was downloaded, pass that same `--datasets` selection to verification.

No tensor deserialization is needed to download or verify the files. A hash match verifies byte identity with the pinned release, not the provenance or quality of the original capture. Dataset updates require an explicit review and change to the pinned release; a mutable `main` revision is never used for tensor downloads.

Network failures retain partial downloads and do not modify existing final files. The downloader follows normal HTTPS redirects and honours standard proxy environment settings. A server without access to Hugging Face and its data-storage endpoints must download elsewhere and copy the files, then run the offline verification command.

## Run the benchmark

After downloading, install the desired codecs and review `benchmark/settings.txt`, dataset selection and scheduler limits before running. `data download` and `data verify` never start measurements or overwrite settings.

## Licence

Dataset tensors and documentation are released under CC BY-SA 4.0; consult the included `LICENSE-DATA` for attribution and scope. The benchmark source code retains its BSD-3-Clause licence. Uploading third-party benchmark results does not change these separate licences.
