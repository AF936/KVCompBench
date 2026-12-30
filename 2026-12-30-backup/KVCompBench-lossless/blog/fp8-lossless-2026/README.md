# Scaled-FP8 lossless compression study

The study compares native codecs, same-codec full-input preprocessing pairs and recorded timing costs.

Figure inputs, all 129 matched pairs and source SHA-256 hashes are in `figures-current-20261204/analysis.json`. The auto/full figures use the 7 December probe-first round `edcf01e9d8a043f09cefda047c020ebd`: 82 of 129 pairs improve compression, and none improves both compression and the recorded equal-weight rate proxy. Run `python plot.py` in that directory with NumPy and Matplotlib installed to regenerate the figures.

## Token-page sweep

The [5 December full-input sweep](page-size-20261205/analysis.md) compares 4–256-token pages using CPU Zstd-3, with payload-only and scale-inclusive accounting reported separately. All 56 configurations passed 1,603,884 byte-exact page round trips. See [CSV](page-size-20261205/results.csv), [JSON and environment](page-size-20261205/results.json), and the source hashes and scripts in that directory. The 40-byte index is a charging convention and excludes global descriptors; this is not a complete production archive benchmark.

The article follows native codec baselines → page geometry → same-codec preprocessing → recorded timing costs. Figure 2 combines all eight page-size series on one axes. Run `python page-size-20261205/plot_page_size.py` to regenerate its SVG and 300-dpi PNG from the recorded results.
