# Full-archive FP8 page-size results

These are the 20 measurements used for the four-series page-size figure on slide 4 of `KVCache无损编码评测与调优_4页.pptx`. The original image in the local presentation archive is byte-identical to the embedded PPT image. The source JSON's local modification time is 2026-11-09 21:19:18 (Asia/Shanghai), before 10 November. This filesystem timestamp records the local snapshot, rather than independently establishing the execution time of every experiment.

## Files

- `token_results_latest.json`: unchanged original snapshot, including other CPU/GPU configurations.
- `page_size_records.json`: the 20 complete CPU records selected by the original script.
- `page_size.csv`: the same points as a compact table, retaining their recorded numeric precision.
- `original_fullonly4.py`: unchanged presentation-building script, including the original data selection and Pillow drawing code. It depends on the surrounding presentation project and is not a standalone plotting command.
- `slide4-page-size.png`: the original image extracted from the supplied PPT.
- `provenance.json`: local source location, snapshot timestamp, selection criteria and SHA-256 hashes.

The selection fixes `method=zstd:3`, `track=vram_access`, `status=complete`, and pages of 16, 32, 64, 128 and 256 tokens, separately for Qwen/DeepSeek E4M3FN/E5M2. All 20 selections have exactly one matching record in the snapshot. This is a full-archive ratio comparison; the PPT describes accounting for scales, descriptors, indices and codebooks.

## Relationship to the older blog figure

This four-series full-archive figure is **different** from `../figures/chunk_size.png`, the older two-panel payload-plus-40-byte-index figure. At 256 tokens, the present Qwen E5M2 value is 1.70056772198282, while the old payload-only study reports approximately 1.709. Do not replace either figure's numerical source with the other. The older two-panel figure's original numerical sweep remains unrecovered.
