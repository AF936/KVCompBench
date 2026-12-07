# AutoSelection

Code lives in benchmark/autoselection. Shared codec adapters, paging and timing remain in benchmark/compression_framework.

Use benchmark/settings.txt for both raw and adaptive experiments. All relative paths resolve from the project root.

- [paths]: input, raw_output, auto_output.
- [autoselection]: baseline, datasets, paths, methods, stage, sample_pages, encode_weight, round_mode, round_id, cuda_visible_devices, probe_first, probe_calibration, probe_calibration_file, min_full_tests.
- [autoselection.scheduler]: enabled, phase_order, cpu_workers, cpu_cores_per_worker, gpus.

Run `python kvbench.py run` for raw measurements and `python kvbench.py autoselect` for configuration selection. `--settings` selects another unified configuration. `--plan` previews AutoSelection without starting measurements. The baseline is explicit and never discovered by modification time.

The raw experiment retains its original settings-run.ini and job identities. AutoSelection saves the resolved unified settings as its own settings-run.ini. A conflicting raw batch/thread/page policy is rejected. Per-table parameters.json and experiment.json are provenance, not additional configuration entry points.

A new round reuses compatible small-slice history for stage A. Historical full-slice records are prediction priors only; B/C selections must be measured this round. Same-round resume reuses completed measurements and stopping state. SQLite round_records retains earlier rounds in the experiment dataset.

Independent tables may run concurrently, but each table's adaptive A/B/C decisions remain sequential. One table per GPU; CPU affinity is separate. Full-slice cells record and validate their serial/parallel measurement context. Small-slice cells keep that context as provenance but are reused when only the scheduling plan changed, because they order candidates and every round re-measures the full-slice cells that publish numbers.

Results live in output/raw/<baseline_id> and output/auto/<experiment_id>. Regenerate the single HTML report with `python benchmark/autoselection/report.py --baseline benchmark/output/raw/BASELINE --run-dir benchmark/output/auto/EXPERIMENT/run --out benchmark/output`.


Stage A samples every valid codec/configuration pair, retaining the existing sampling positions and compatible small-slice reuse. Stages B and C retain their existing base-codec classification, adaptive candidate selection, and stopping rules. The published 2026-12-04 round contains 1,700 small-slice and 230 full-slice successful records across six BF16 model/path tables. LC Search page-contract mismatches and unsupported routes remain explicitly omitted.

### Probe-first ordering

Stages B and C decide which configuration to measure next. The default policy infers the gain of a configuration from other codecs measured with the same configuration. `probe_first = true` replaces that inference with the codec's own stage-A sample, scaled by a calibration factor and weighted by the sampled throughput:

```
estimated_gain = sample_gain * calibration
utility        = estimated_gain * log1p(sample_throughput)
```

`probe_calibration` selects the factor: `auto` recomputes the median full/sample ratio per codec family from the pairs the table has already measured (pooled across families until a family has two pairs, 1.0 before any pair exists), `none` never scales, and `file` reads `probe_calibration_file`, a JSON object of codec family to factor. `min_full_tests` sets how many full-slice configurations stage B measures per non-base codec; it defaults to 5, which is the previous fixed budget.

The switch only reorders candidates. It reuses the stage-A small records, so it adds no measurement, changes no cell identity, and leaves the fingerprints untouched. With `probe_first = false` the previous ordering, stored tables and command lines are unchanged.


Unified display reports are generated at `benchmark/output/index.html` and `benchmark/output/heatmap.html`. The combined lookup snapshot remains in `benchmark/output/auto/full/run`; original BF16/FP8 records and archived per-experiment reports are retained.
