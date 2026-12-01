# Adaptive preprocessing selection

AutoSelection consumes a verified, full-slice raw benchmark and uses its page
layout, actual encode/decode batch sizes, codec installations and timing contract.
It runs through the interpreter selected by the existing manifest-managed setup.

```sh
python kvbench.py autoselect --baseline benchmark/output/full --gpu GPU-UUID --plan
python kvbench.py autoselect --baseline benchmark/output/full --gpu GPU-UUID
```

Input tensors must match the raw jobs' SHA-256 hashes. BF16 datasets are selected
by default. `--datasets`, `--paths` and `--methods` restrict the experiment.
The default path order is GPU-GPU, CPU-GPU, then CPU-CPU. Each dataset and path
has a separate SQLite lookup table under `BASELINE/autoselection/run`.

The adaptive A/B/C policy samples all 17 preprocessing configurations on five
distinct representative codecs, then measures up to five globally ranked or
uncertain configurations for each remaining codec. Stage C supplements the base
codecs until the frontier stabilizes. Codec levels are balanced by codec family;
dominated candidates can stop early. Compression improvements are normalized to
the matching raw codec. Throughput is aggregated through elapsed time, with a
configurable encode/decode weight. The Pareto frontier and its knee summarize the
tradeoff. This is an adaptive search, not an exhaustive full-slice configuration
sweep.

Each cell records its installation, relevant source, input, runtime, preprocessing,
batch and sampling contracts. Matching successful cells are reused. Stale and
failed cells are archived before replacement; changed raw numerical results alone
do not invalidate measurements. Changed inputs, batch sizes or relevant codec
implementations can require remeasurement. Checkpoints are machine-specific, so
copying them to a different runtime does not guarantee reuse.

Reports combine raw benchmark points with verified preprocessing combinations.
Heatmaps retain small-slice `S` markers. The report displays decimal GB/s and
separate compression-ratio, encode and decode views. Both versions are offline
HTML documents with an embedded Plotly bundle.

```sh
python benchmark/compression_framework/autoselection/report.py \
  --baseline benchmark/output/full \
  --run-dir benchmark/output/full/autoselection/run \
  --out benchmark/output/full/autoselection/report
# Add --detailed for the detailed report.
```

SplitZip workers release synchronized warmup buffers before preparing the timed
batch. The decode batch remains the raw benchmark's full batch; the official
backend call and CUDA-event timing boundary are preserved. The memory policy is
part of SplitZip's cell identity and does not invalidate unrelated codecs.
