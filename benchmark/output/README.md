# Current benchmark and AutoSelection results

Snapshot: 2026-12-04, RTX 5090 node 3060.

- [Raw benchmark report](raw/full/heatmap.html): 360 result rows; CSV, source summaries, worker contracts, and run settings are included.
- [BF16 AutoSelection report](auto/bf16/report/index.html): 1930 stored measurements across six model/path tables, including small-slice and full-slice observations. SQLite checkpoints and exported tables are included.
- [Publication manifest](publication-manifest.json): source location, per-file SHA-256 hashes, table counts, and excluded debug artifacts.

Previously published result collections are stored in the repository-level `history/` directory. Input tensors, installed codec environments, per-page progress journals, transient SQLite sidecars, lock files, and text logs are excluded. The source experiment remains unchanged on the server.
