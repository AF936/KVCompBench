# Local benchmark outputs

The default experiment directory is `latest/`. Use `--output benchmark/output/<name>` to isolate runs.

Each experiment directory contains `results.json`, an offline `index.html`, and the `native/` and `preprocessing/` state required for resume. The viewer accepts the unified `results.json`; this directory is not included in the website build.

The result file records dataset dtype, shape, page geometry, source metadata, input hashes, and raw-bundle record information, so viewing the result does not require the original input. To publish a result, copy it to `show/<experiment>/results.json`; the next site build adds it to the showcased experiment list.
