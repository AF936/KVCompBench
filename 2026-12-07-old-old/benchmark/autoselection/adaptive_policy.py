"""Adaptive scheduling shared by CPU and GPU experiments."""
import math
import statistics as stats

POLICY_VERSION = "adaptive-abc-v2"


def codec_family(codec):
    return codec.split(":")[0]


def balanced(points):
    groups = {}
    for point in points:
        groups.setdefault(codec_family(point["codec"]), []).append(point)
    return [dict(cr=stats.median(p["cr"] for p in values),
                 raw_cr=stats.median(p["raw_cr"] for p in values),
                 enc=sum(p["raw_bytes"] for p in values) /
                     sum(p["raw_bytes"] / p["enc"] for p in values),
                 dec=sum(p["raw_bytes"] for p in values) /
                     sum(p["raw_bytes"] / p["dec"] for p in values))
            for values in groups.values()]


def rank(points, configs, codec):
    candidates = []
    for config in configs:
        observed = [p for p in points if p["config"] == config
                    and codec_family(p["codec"]) != codec_family(codec)]
        full = [p for p in observed if p["scope"] == "full"]
        values = balanced(full or [p for p in observed if p["scope"] == "small"])
        ratios = [p["cr"] / p["raw_cr"] for p in values]
        score = stats.median(p["cr"] for p in values) / stats.median(
            p["raw_cr"] for p in values) if values else 1.0
        uncertainty = stats.stdev(ratios) / math.sqrt(len(ratios)) if len(ratios) > 1 else 1.0
        uncertainty = math.hypot(uncertainty, max((p.get("sampling_uncertainty", 0) for p in observed), default=0))
        throughput = len(values) / sum(.5 / p["enc"] + .5 / p["dec"] for p in values) if values else 0
        candidates.append(dict(config=config, score=score, uncertainty=uncertainty,
                               throughput=throughput, upper=score + 2 * uncertainty))
    for candidate in candidates:
        candidate["utility"] = candidate["score"] * math.log1p(candidate["throughput"])
    return sorted(candidates, key=lambda p: (-p["utility"], p["config"]))


def enters_frontier(candidate, points, margin):
    full = [p for p in points if p["scope"] == "full"]
    return not any(p["normalized_cr"] >= candidate["upper"] * (1 + margin)
                   and p["throughput"] >= candidate["throughput"] * (1 + margin)
                   for p in full)


def knee_signature(points):
    full = [p for p in points if p["scope"] == "full"]
    if not full:
        return None
    ordered = sorted(full, key=lambda p: (-p["throughput"], -p["normalized_cr"]))
    front = []
    for point in ordered:
        if not front or point["normalized_cr"] > front[-1]["normalized_cr"]:
            front.append(point)
    first, last = front[0], front[-1]
    dx = first["throughput"] - last["throughput"]
    dy = last["normalized_cr"] - first["normalized_cr"]
    if len(front) < 3 or dx == 0 or dy == 0:
        best = first
    else:
        best = max(front, key=lambda p:
                   (p["throughput"] - last["throughput"]) / dx +
                   (p["normalized_cr"] - first["normalized_cr"]) / dy - 1)

    return best["config"], best["codec"], best["throughput"], best["normalized_cr"]



def run_schedule(db, rows, base, configs, stage, get_points, measure,
                 min_gain=0.01, patience=3, get_prediction_points=None, progress=None,
                 ranker=None, min_full_tests=5):
    prediction_points = get_prediction_points or get_points
    def order(codec):
        # The heuristic stays the default; a probe ranker only reorders the same
        # candidates and falls back to it when a sample measurement is missing.
        points = prediction_points()
        if ranker is None:
            return rank(points, configs, codec)
        return ranker(points, configs, codec, lambda: rank(points, configs, codec))
    state = progress.progress() if progress else {}
    def save():
        if progress:
            progress.progress(state)
    def attempted(codec):
        return {r[0] for r in db.execute(
            "SELECT DISTINCT config FROM results WHERE codec=? AND scope='full'", (codec,))}

    # Cover every valid codec/configuration pair with the existing small-slice policy.
    for codec in sorted({codec for _, codec in rows}):
        for config in configs:
            measure(codec, config, "small")
    if stage == "A":
        return
    nonbase = sorted({codec for _, codec in rows} - set(base),
                     key=lambda c: (codec_family(c), c))
    for codec in nonbase:
        if codec in state.get("b_complete", []):
            continue
        while len(attempted(codec)) < min(min_full_tests, len(configs)):
            tested = attempted(codec)
            ranked = order(codec)
            remaining = [p for p in ranked if p["config"] not in tested]
            if not remaining:
                break
            if len(tested) < 2:
                candidate = remaining[0]
            else:
                candidate = max(remaining, key=lambda p: (p["upper"], p["uncertainty"]))
                observed = [p["normalized_cr"] for p in get_points()
                            if p["codec"] == codec and p["scope"] == "full"]
                if observed and not enters_frontier(candidate, get_points(), min_gain):
                    break
            measure(codec, candidate["config"], "full")
        state.setdefault("b_complete", []).append(codec)
        save()
    if stage != "C":
        return
    def frontier_signature(points):
        full = sorted((p for p in points if p["scope"] == "full"),
                      key=lambda p: -p["throughput"])
        frontier = []
        for point in full:
            if not frontier or point["normalized_cr"] > frontier[-1][1]:
                frontier.append((point["throughput"], point["normalized_cr"]))
        return frontier

    if state.get("c_complete"):
        return
    stale = state.get("c_stale", 0)
    while stale < patience:
        candidates = []
        points = get_points()
        for codec in base:
            tested = attempted(codec)
            for prediction in order(codec):
                if prediction["config"] not in tested:
                    candidates.append((prediction["upper"], prediction["throughput"],
                                       codec, prediction["config"]))
        if not candidates:
            break
        upper, _, codec, config = max(candidates)
        best = max((p["normalized_cr"] for p in points if p["scope"] == "full"), default=1)
        if not enters_frontier(dict(upper=upper, throughput=_), points, min_gain):
            break
        before_knee = knee_signature(points)
        before_front = frontier_signature(points)
        measure(codec, config, "full")
        after_front = frontier_signature(get_points())
        after = max((p["normalized_cr"] for p in get_points() if p["scope"] == "full"), default=1)
        stale = 0 if after > best * (1 + min_gain) or after_front != before_front or knee_signature(get_points()) != before_knee else stale + 1
        state["c_stale"] = stale
        save()
    state["c_complete"] = True
    save()
