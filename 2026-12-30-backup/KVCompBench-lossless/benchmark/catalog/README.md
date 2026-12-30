# Benchmark catalog and profiles

The governance model is informed by SDRBench's emphasis on reference datasets,
fixed revisions, provider citations and consistent comparison protocols
(<https://sdrbench.github.io/>). KV-compression-specific fields and metrics
remain defined by this project; lossy quality metrics such as PSNR and NRMSE
are intentionally not imported.

`catalog.json` is the versioned dataset registry. Each dataset entry contains
the model, component, variant, storage dtype, shape, axes, page geometry,
source hashes and distribution information required to reproduce a run.

External collections use an artifact pattern instead of embedding user data.
The M05 linear-state collection is an example: users provide a root containing
the documented `pt/` and `evidence/` directories.

## Catalog commands

```bash
python3 kvbench.py catalog list
python3 kvbench.py catalog list --collection primary-kv
python3 kvbench.py catalog show common_qwen_fp8_e4m3fn
python3 kvbench.py catalog path common_qwen_fp8_e4m3fn
python3 kvbench.py catalog verify common_qwen_fp8_e4m3fn
python3 kvbench.py catalog codecs --profile paper-5090
python3 kvbench.py catalog resolve m05-linear-state short_conv_state \
  --sample CHAT-01 --stage decode_end --rank 0 --root /path/to/ready
```

`catalog verify` checks file size and SHA-256. `catalog resolve` only resolves
the expected path for an external collection; it does not modify the files.

## Profiles

Profiles pin the intended codec set, execution routes, command flags and
settings overrides:

```bash
python3 kvbench.py profiles list
python3 kvbench.py profiles show paper-5090
python3 kvbench.py profiles apply core-cpu --output benchmark/settings.core-cpu.txt
```

The command uses an existing machine-local `benchmark/settings.txt` as its base
when available, otherwise `benchmark/settings.example.txt`.

The generated settings file is a starting point. Dataset selection, GPU UUIDs
and local paths still need to match the target machine.

## Result domains

`schemas/result-record.schema.json` separates:

- `correctness`: verified blocks and validation status
- `storage`: raw/compressed bytes and compression ratio
- `serving`: encode/decode rates and timing boundaries

`scripts/split_result_domains.py` converts an existing `result.csv` into these
three views.

## Codec cards and citations

`codec-cards.json` records route, dtype, profile, parameterization and
correctness constraints for codec families. The authoritative installation
revision remains in each codec package's `install.json`.

Dataset and codec cards must include the provider citation. Dataset revision,
archive hashes, codec version and environment receipts are part of a
reproducible result.

## Contribution and leaderboard

See `CONTRIBUTING.md` for dataset, codec and result intake.
See `leaderboard/README.md` for immutable result snapshots.
