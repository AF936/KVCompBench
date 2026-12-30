# Contribution protocol

New datasets, codecs and published results enter the benchmark through versioned
machine-readable cards. A contribution is complete when the card, evidence and
reproduction command are available together.

## Dataset contributions

1. Use `templates/dataset-card.json`.
2. Record model, component, variant, dtype, shape, axes and page geometry.
3. Record source revision, licence, citation, input hashes and tensor hashes.
4. State whether the data is native, requantized, derived or an external package.
5. Provide an automated verification command and expected file count.
6. Do not replace an existing card silently. Add a new variant or version.

## Codec contributions

1. Use `templates/codec-card.json`.
2. Declare supported devices, routes, dtypes, frame formats and batching.
3. Pin dependencies and native artifacts through `install.json`.
4. Record every configuration that affects compression or timing.
5. Provide CPU round-trip checks and opt-in GPU checks.
6. State whether timing covers codec calls, framing, transfer or full pages.

## Result contributions

1. Use `templates/result-record.json`.
2. Record dataset, codec, route, page geometry and timing version.
3. Keep correctness, storage and serving fields separate.
4. Include repetitions, warmup, CPU affinity and GPU identity.
5. Include the command, environment receipt and source hashes.
6. Report sampled or incomplete results as sampled; never aggregate them as full data.

## Review checklist

- Input bytes and metadata reproduce the stated hashes.
- Codec version and configuration are pinned.
- Unsupported combinations are omissions, not zero measurements.
- Throughput units and timing boundaries are explicit.
- Results include a machine-readable record and a human-readable data card.
- Licences and provider citations permit publication.
