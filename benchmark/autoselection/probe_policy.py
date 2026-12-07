"""Probe-first ordering for AutoSelection scheduling.

Stage A already measures every codec/configuration pair on a small page sample.
The default policy ignores those values when it orders the expensive full-slice
measurements: ``adaptive_policy.rank`` scores a configuration by the median gain
of *other* codecs measured with the same configuration.  Probe-first instead
uses the codec's own sample and scores candidates as

    estimated_gain = sample_gain * calibration
    utility        = estimated_gain * log1p(sample_throughput)

``calibration`` is the median ratio between full-slice and sample gain on the
pairs of the same table, so a sample that systematically understates the full
gain is corrected instead of being taken at face value.

This module only reads published points; it stores no measurements and changes
no measurement identity.  ``probe_first`` in ``benchmark/settings.txt`` selects
it, and ``adaptive_policy.run_schedule`` accepts the callable built here.
"""
import json
import math
from pathlib import Path
import statistics as stats

POLICY_VERSION = "probe-first-v1"
MIN_FAMILY_PAIRS = 2
MIN_POOLED_PAIRS = 3
DEFAULT_FACTOR = 1.0


def codec_family(codec):
    return codec.split(":")[0]


def median(values, default=DEFAULT_FACTOR):
    usable = [value for value in values if value and math.isfinite(value) and value > 0]
    return stats.median(usable) if usable else default


def calibrate(points, route=""):
    """Estimate per-family full/sample gain ratios from one table's measurements.

    A family needs ``MIN_FAMILY_PAIRS`` pairs before its own median is trusted;
    otherwise the pooled median of every family fills in, and a table that has
    not measured any pair yet calibrates at 1.0.
    """
    pairs = {}
    for point in points:
        if point.get("scope") not in ("small", "full"):
            continue
        pairs.setdefault((point["config"], point["codec"]), {})[point["scope"]] = point
    ratios, pooled = {}, []
    for scopes in pairs.values():
        sample, full = scopes.get("small"), scopes.get("full")
        if sample is None or full is None:
            continue
        if not sample.get("normalized_cr") or not full.get("normalized_cr"):
            continue
        ratio = full["normalized_cr"] / sample["normalized_cr"]
        if not math.isfinite(ratio) or ratio <= 0:
            continue
        ratios.setdefault(codec_family(sample["codec"]), []).append(ratio)
        pooled.append(ratio)
    families = {family: stats.median(values) for family, values in ratios.items()
                if len(values) >= MIN_FAMILY_PAIRS}
    return dict(route=route, families=families,
                pooled=median(pooled) if len(pooled) >= MIN_POOLED_PAIRS else DEFAULT_FACTOR,
                pairs=len(pooled))


def factor(calibration, family):
    if not calibration:
        return DEFAULT_FACTOR
    return calibration.get("families", {}).get(family, calibration.get("pooled", DEFAULT_FACTOR))


def load_calibration(filename):
    """Read an explicit calibration table: a JSON object of family -> factor.

    Keys may carry a route prefix (``GPU-GPU/nvcomp-zstd``); the suffix is used
    because one run covers a single route.
    """
    data = json.loads(Path(filename).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("probe calibration file must hold a JSON object of factors")
    families = {}
    for key, value in data.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"invalid probe calibration factor for {key!r}") from None
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"invalid probe calibration factor for {key!r}")
        families[str(key).rsplit("/", 1)[-1]] = number
    return dict(route="", families=families, pooled=DEFAULT_FACTOR, pairs=0)


def score(sample, calibration, codec):
    """One candidate from the codec's own sample measurement."""
    gain = sample.get("normalized_cr") or DEFAULT_FACTOR
    scale = factor(calibration, codec_family(codec))
    throughput = max(sample.get("throughput") or 0.0, 0.0)
    uncertainty = sample.get("sampling_uncertainty") or 0.0
    estimate = gain * scale
    return dict(config=sample["config"], probe=True, sample_gain=gain, calibration=scale,
                score=estimate, uncertainty=uncertainty, throughput=throughput,
                upper=estimate * (1 + 2 * uncertainty),
                utility=estimate * math.log1p(throughput))


def rank_points(points, configs, codec, calibration, heuristic=None):
    """Order the configurations of one codec by probe value.

    ``heuristic`` builds the default ranking and is consulted only for
    configurations whose sample measurement is missing or failed, so a partial
    table still yields a complete candidate list.
    """
    samples = {}
    for point in points:
        if point.get("scope") == "small" and point["codec"] == codec:
            samples.setdefault(point["config"], point)
    fallback = None
    ordered = []
    for config in configs:
        sample = samples.get(config)
        if sample is not None:
            ordered.append(score(sample, calibration, codec))
            continue
        if fallback is None:
            fallback = {entry["config"]: entry for entry in (heuristic() if heuristic else [])}
        entry = fallback.get(config)
        if entry is not None:
            ordered.append(dict(entry, probe=False))
    return sorted(ordered, key=lambda entry: (-entry["utility"], entry["config"]))


def ranker(route="", calibration="auto", calibration_file=""):
    """Build the callable accepted by ``adaptive_policy.run_schedule``.

    ``calibration`` is ``auto`` (recompute from the table on every query),
    ``none`` (never scale) or ``file`` (fixed factors).
    """
    if calibration not in ("auto", "none", "file"):
        raise ValueError(f"unknown probe calibration mode: {calibration}")
    fixed = load_calibration(calibration_file) if calibration == "file" else None
    neutral = dict(route=route, families={}, pooled=DEFAULT_FACTOR, pairs=0)

    def rank_probe(points, configs, codec, heuristic=None):
        table = fixed if fixed is not None else (neutral if calibration == "none"
                                                 else calibrate(points, route))
        return rank_points(points, configs, codec, table, heuristic)
    return rank_probe
