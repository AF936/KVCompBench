# Historical numerical material — 9 November 2026

`fp8_preprocessing_256token.csv` preserves the original 130-row preprocessing comparison, including model, FP8 format, page tokens, transform, codec, compression ratio, and CPU preprocessing-plus-encoding throughput. Its original column labels, rounding, and bytes are retained. The ratio and throughput columns are labeled as three-layer samples; these values must not be described as full-export measurements.

All rows use 256-token pages. This CSV is **not** the numerical source of the page-size sweep in [`../figures/chunk_size.png`](../figures/chunk_size.png), and cannot reproduce that curve.

The local archive contained this CSV alongside `report_image1.png`. The latter is byte-identical to the archived page-size figure (SHA-256 `93aac8b6b5020ee980d43960a452610670f272b66e80e3b87de9aa0716c5e4b5`). The accompanying presentation-building script identifies the source as a historical FP8 KVCache lossless-compression and preprocessing comparison dated 2026-11-09. This establishes the shared report provenance, rather than the numerical origin of each plotted point.

The original page-size sweep CSV/JSON and its plotting script have not been recovered. The existing PNG remains the available record of that figure; no curve values have been inferred from its pixels.

Historical measurements account for FP8 payload and a 40-byte index per frame, excluding scales. They use different captures and coverage from the current scaled-FP8 benchmark. See [`provenance.json`](provenance.json) for the original local location and file hashes.
