# Published benchmark results

- [Combined BF16 and FP8 AutoSelection](index.html)
- [Native benchmark heatmap](heatmap.html)
- Raw benchmark: `raw/full/` (360 verified rows).
- Original BF16 AutoSelection: `auto/bf16/` (1,930 measurements).
- Original FP8 AutoSelection: `auto/fp8/` (3,773 measurements).
- Combined display snapshot: `auto/full/` (18 tables, 5,703 measurements).

Separate model, precision and route tables are retained. Original measurement directories are preserved. Generate reports with `python scripts/build_report_site.py`. Throughput is displayed in decimal GB/s. The combined snapshot is for report generation, not resuming measurement rounds.
