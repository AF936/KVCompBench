# AutoSelection

Code lives in benchmark/autoselection. Shared codec adapters, paging and timing remain in benchmark/compression_framework.

Use benchmark/settings.txt for both raw and adaptive experiments. All relative paths resolve from the project root.

- [paths]: input, raw_output, auto_output.
- [autoselection]: baseline, datasets, paths, methods, stage, sample_pages, encode_weight, round_mode, round_id, cuda_visible_devices.
- [autoselection.scheduler]: enabled, phase_order, cpu_workers, cpu_cores_per_worker, gpus.

Run `python kvbench.py run` for raw measurements and `python kvbench.py autoselect` for configuration selection. `--settings` selects another unified configuration. `--plan` previews AutoSelection without starting measurements. The baseline is explicit and never discovered by modification time.

The raw experiment retains its original settings-run.ini and job identities. AutoSelection saves the resolved unified settings as its own settings-run.ini. A conflicting raw batch/thread/page policy is rejected. Per-table parameters.json and experiment.json are provenance, not additional configuration entry points.

A new round reuses compatible small-slice history for stage A. Historical full-slice records are prediction priors only; B/C selections must be measured this round. Same-round resume reuses completed measurements and stopping state. SQLite round_records retains earlier rounds in the experiment dataset.

Independent tables may run concurrently, but each table's adaptive A/B/C decisions remain sequential. One table per GPU; CPU affinity is separate. Serial and parallel contexts are validated per cell.

Results live in output/raw/<baseline_id> and output/auto/<experiment_id>. Regenerate the single HTML report with `python benchmark/autoselection/report.py --baseline benchmark/output/raw/BASELINE --run-dir benchmark/output/auto/EXPERIMENT/run --out benchmark/output`.


Stage A samples every valid codec/configuration pair, retaining the existing sampling positions and compatible small-slice reuse. Stages B and C retain their existing base-codec classification, adaptive candidate selection, and stopping rules. The published 2026-12-04 round contains 1,700 small-slice and 230 full-slice successful records across six BF16 model/path tables. LC Search page-contract mismatches and unsupported routes remain explicitly omitted.


Unified display reports are generated at `benchmark/output/index.html` and `benchmark/output/heatmap.html`. The combined lookup snapshot remains in `benchmark/output/auto/full/run`; original BF16/FP8 records and archived per-experiment reports are retained.
