"""Successive KV-page codec selection with an external KVCompBench baseline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression_framework"))
from input_collection import dataset_id, dataset_filename

import argparse
import csv
import hashlib
import json
import math
import platform
import sqlite3
import statistics as stats
import time

import numpy as np
import torch

from preprocessing_configs import CONFIGS, COMPOSITIONS

CLASSICS = ("zstd:3", "lz4", "zlib:6", "bz2", "lzma", "gzip", "snappy", "identity")


def transform(raw, config, size, width, word, inverse=False):
    if config not in CONFIGS:
        raise ValueError(f"Unknown preprocessing configuration: {config}")
    if config in COMPOSITIONS:
        steps = COMPOSITIONS[config]
        for step in reversed(steps) if inverse else steps:
            raw = transform(raw, step, size, width, word, inverse)
        return raw
    if config == "channel-bitplanes":
        first, second = ("bitplanes", "channel") if inverse else ("channel", "bitplanes")
        return transform(transform(raw, first, size, width, word, inverse),
                         second, size, width, word, inverse)
    data = np.frombuffer(raw, dtype="<u2" if word == 2 else "u1", count=size // word)
    if config in ("delta", "xor"):
        if inverse:
            output = (np.add.accumulate(data, dtype=data.dtype) if config == "delta"
                      else np.bitwise_xor.accumulate(data))
        else:
            output = data.copy()
            output[1:] = (data[1:] - data[:-1] if config == "delta"
                          else data[1:] ^ data[:-1])
    elif config == "bitplanes":
        shifts = np.arange(word * 8 - 1, -1, -1)
        if inverse:
            bits = np.unpackbits(data.view("u1")).reshape(len(shifts), -1)
            output = (bits.astype(data.dtype) << shifts[:, None]).sum(axis=0).astype(data.dtype)
        else:
            output = np.packbits(((data[None, :] >> shifts[:, None]) & 1).astype("u1"))
    elif config == "bytesplit":
        shape = (word, -1) if inverse else (-1, word)
        output = data.view("u1").reshape(shape).T.copy()
    elif not inverse:
        output = data.reshape(-1, width).T.copy()
        if config == "channel-delta":
            output[:, 1:] = output[:, 1:] - output[:, :-1]
        if config == "channel-xor":
            output[:, 1:] = output[:, 1:] ^ output[:, :-1]
    else:
        output = data.reshape(width, -1)
        if config == "channel-delta":
            output = np.add.accumulate(output, axis=1, dtype=data.dtype)
        if config == "channel-xor":
            output = np.bitwise_xor.accumulate(output, axis=1)
        output = output.T.copy()
    return output.tobytes() + raw[size:]


def measure(pages, runtime, config, indices):
    from codec_timing import Encoder

    encoder = Encoder(runtime, pages[0])
    decoder = runtime.cpu_decoder()
    repeats = []
    for _ in range(2):
        enc = dec = compressed = original = 0
        warmed = set()
        for index in indices:
            raw = pages[index]
            size = pages.descriptor(index)["data_bytes"]
            params = config, size, pages.shape[-1], pages.element_bytes

            def run():
                start = time.perf_counter()
                prepared = transform(raw, *params)
                forward = time.perf_counter() - start
                frame, codec_seconds, *_ = encoder.measure(prepared)
                encode_seconds = forward + codec_seconds
                start = time.perf_counter()
                restored = transform(decoder(frame, len(raw)), *params, inverse=True)
                decode_seconds = time.perf_counter() - start
                if restored != raw:
                    raise ValueError(f"Byte mismatch at page {index}")
                return len(frame), encode_seconds, decode_seconds

            if len(raw) not in warmed:
                run()
                warmed.add(len(raw))
            length, enc_seconds, dec_seconds = run()
            enc += enc_seconds
            dec += dec_seconds
            original += len(raw)
            compressed += length
        repeats.append(dict(cr=original/compressed, enc=original/enc/2**20,
                            dec=original/dec/2**20, original=original, compressed=compressed))
    return {key: stats.median(r[key] for r in repeats) for key in ("cr", "enc", "dec")} | {
        "repeats": repeats, "pages": len(indices), "verify": True,
    }


def frontier(points):
    ordered = sorted(points, key=lambda p: (-p["throughput"], -p["normalized_cr"],
                                           p["config"], p.get("codec", "")))
    front = []
    for point in ordered:
        if not front or point["normalized_cr"] > front[-1]["normalized_cr"]:
            front.append(point)
    if len(front) < 3:
        return front, front[0] if front else None
    first, last = front[0], front[-1]
    def distance(point):
        x = (point["throughput"] - last["throughput"]) / (first["throughput"] - last["throughput"])
        y = (point["normalized_cr"] - first["normalized_cr"]) / (last["normalized_cr"] - first["normalized_cr"])
        return x + y - 1
    return front, max(front, key=distance)


def publish(db, rows, out, weight, round_start, omissions):
    active = db.execute("SELECT 1 FROM sqlite_master WHERE name='active_round'").fetchone()
    active = db.execute("SELECT id FROM active_round").fetchone() if active else None
    identifier = active[0] if active else None
    origins = {tuple(r[:4]): r[4] for r in db.execute(
        "SELECT dataset,config,codec,scope,origin_round FROM round_records WHERE round_id=?", (identifier,))} if identifier else {}
    measurements = {}
    cells = []
    for dataset, config, codec, scope, value, when in db.execute("SELECT * FROM results"):
        if config not in CONFIGS or (dataset, codec) not in rows:
            continue
        item = json.loads(value)
        raw = rows[dataset, codec]
        item.update(dataset=dataset, config=config, family=CONFIGS[config], codec=codec,
                    scope=scope, measured_this_run=when >= round_start,
                    frame_format=raw["frame_format"], raw_cr=float(raw["compression_ratio"]))
        if identifier:
            item.update(round_id=identifier, source_round=origins.get((dataset, config, codec, scope)),
                        measured_this_round=origins.get((dataset, config, codec, scope)) == identifier)
            item["measured_this_run"] = item["measured_this_round"]
        measurements.setdefault((config, codec, scope), {})[dataset] = item
        cells.append(item)
    points = []
    for (config, codec, scope), values in measurements.items():
        expected = {dataset for dataset, name in rows if name == codec}
        if set(values) != expected or not all(v["verify"] for v in values.values()):
            continue
        items = list(values.values())
        enc = sum(v["repeats"][0]["original"] for v in items) / sum(
            v["repeats"][0]["original"]/v["enc"] for v in items)
        dec = sum(v["repeats"][0]["original"] for v in items) / sum(
            v["repeats"][0]["original"]/v["dec"] for v in items)
        points.append(dict(config=config, family=CONFIGS[config], codec=codec, scope=scope,
                           cr=stats.median(v["cr"] for v in items),
                           raw_cr=stats.median(v["raw_cr"] for v in items),
                           raw_bytes=sum(v["repeats"][0]["original"] for v in items), enc=enc, dec=dec,
                           normalized_cr=stats.median(v["cr"] for v in items) /
                           stats.median(v["raw_cr"] for v in items),
                           throughput=1/(weight/enc+(1-weight)/dec),
                           measured_this_run=any(v["measured_this_run"] for v in items),
                           sampling_uncertainty=stats.median(
                               v.get("sample_cr_se", 0) / v["raw_cr"] for v in items),
                           sample_groups=[g for v in items for g in v.get("sample_groups", [])]))
    fronts = {}
    for scope in ("small", "full"):
        front, knee = frontier([p for p in points if p["scope"] == scope])
        fronts[scope] = dict(frontier=front, knee=knee)
    lookup = {f"{p['config']}/{p['codec']}/{p['scope']}": p for p in points}
    codecs = sorted({codec for _, codec in rows})
    table = {config: {codec: {scope: lookup.get(f"{config}/{codec}/{scope}")
                              for scope in ("small", "full")} for codec in codecs} for config in CONFIGS}
    aggregates = []
    for scope in ("small", "full"):
        for config in CONFIGS:
            values = [point for point in points if point["scope"] == scope and point["config"] == config]
            if not values:
                continue
            from adaptive_policy import balanced
            coverage = len(values)
            values = balanced(values)
            cr = stats.median(point["cr"] for point in values)
            raw_cr = stats.median(point["raw_cr"] for point in values)
            enc = len(values) / sum(1 / point["enc"] for point in values)
            dec = len(values) / sum(1 / point["dec"] for point in values)
            aggregates.append(dict(config=config, family=CONFIGS[config], scope=scope,
                                   cr=cr, raw_cr=raw_cr, codec_count=len(values), measured_levels=coverage,
                                   coverage=coverage / len(codecs), enc=enc, dec=dec,
                                   normalized_cr=cr / raw_cr,
                                   throughput=1 / (weight / enc + (1 - weight) / dec)))
    aggregate_fronts = {}
    for scope in ("small", "full"):
        front, knee = frontier([point for point in aggregates if point["scope"] == scope])
        aggregate_fronts[scope] = dict(frontier=front, knee=knee)
    report = dict(omissions=omissions, table=table, points=points, fronts=fronts,
                  measurements=cells, aggregates=aggregates, aggregate_fronts=aggregate_fronts)
    if identifier:
        report.update(round_id=identifier, round_started_ns=round_start, historical_full_use="prediction_only")
    temp = out / "table.tmp"
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(out / "table.json")
    return points


def choose(points, codec, limit):
    candidates = []
    for config in CONFIGS:
        observed = [p for p in points if p["config"] == config and p["scope"] == "full"
                    and p["codec"].split(":")[0] != codec.split(":")[0]]
        if not observed:
            observed = [p for p in points if p["config"] == config and p["scope"] == "small"
                        and p["codec"].split(":")[0] != codec.split(":")[0]]
        scores = [p["normalized_cr"] for p in observed]
        score = (stats.median(p["cr"] for p in observed) /
                 stats.median(p["raw_cr"] for p in observed)) if observed else 0
        candidates.append((config, score,
                           stats.pstdev(scores) if scores else math.inf))
    best = sorted(candidates, key=lambda c: (-c[1], c[0]))[:2]
    rest = sorted((c for c in candidates if c not in best), key=lambda c: (-c[2], -c[1], c[0]))
    return [c[0] for c in (best + rest)[:limit]]


def main(dataset=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("benchmark", "input", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--stage", choices=("A", "B", "C"), default="C")
    parser.add_argument("--small-per-file", type=int, default=8)
    parser.add_argument("--encode-weight", type=float, default=0.5)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--round-id")
    parser.add_argument("--probe-first", action="store_true",
                        help="Order full-slice measurements by sample values instead of "
                             "cross-codec inference")
    parser.add_argument("--probe-calibration", choices=("auto", "none", "file"), default="auto",
                        help="How to correct sample gain: auto recomputes, none never scales, "
                             "file reads --probe-calibration-file")
    parser.add_argument("--probe-calibration-file", type=Path)
    parser.add_argument("--min-full-tests", type=int, default=5)
    args = parser.parse_args()
    if args.small_per_file <= 0 or not 0 <= args.encode_weight <= 1:
        parser.error("Invalid sampling count or weight")
    if args.min_full_tests < 1:
        parser.error("min_full_tests must be positive")
    if args.probe_calibration == "file" and not (
            args.probe_calibration_file and args.probe_calibration_file.is_file()):
        parser.error("--probe-calibration file requires an existing --probe-calibration-file")
    probe, ranker = None, None
    if args.probe_first:
        import probe_policy
        ranker = probe_policy.ranker("CPU-CPU", args.probe_calibration,
                                     args.probe_calibration_file or "")
        probe = dict(version=probe_policy.POLICY_VERSION, mode=args.probe_calibration,
                     file=str(args.probe_calibration_file or ""),
                     min_full_tests=args.min_full_tests)
    root = args.benchmark.resolve()
    sys.path[:0] = [str(root/"benchmark"), str(root/"benchmark/compression_framework")]
    from adapters.benchmark_cpu import CPUBackend
    from benchmark_routes import discover_routes
    from kv_pages import Pages

    from baseline_config import load_manifest

    result = args.baseline.resolve()
    manifest = load_manifest(result, args.input, dataset)
    omissions = {}
    candidates = {}
    for row in csv.DictReader((result/"result.csv").open(newline="", encoding="utf-8")):
        if dataset_filename(row["dataset"]) not in manifest:
            continue
        key = row["dataset"], row["codec"]
        if row["execution_path"] != "CPU-CPU":
            omissions["/".join((*key, row["execution_path"]))] = "CPU-only local runner"
        elif row["validation_only"] == "False" and row["verified_blocks"] == row["blocks"]:
            candidates[key] = row

    args.output.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.output/"progress.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS results(dataset,config,codec,scope,value,when_ns,PRIMARY KEY(dataset,config,codec,scope))")
    db.execute("CREATE TABLE IF NOT EXISTS metadata(spec TEXT, PRIMARY KEY(spec))")
    db.execute("CREATE TABLE IF NOT EXISTS schedule(codec,stage,configs,PRIMARY KEY(codec,stage))")
    from round_state import RoundState, check_inputs
    check_inputs(db, manifest)
    from cell_identity import prepare
    candidates, incompatible = prepare(db, args, manifest, candidates, "CPU-CPU", CONFIGS)
    round_state = RoundState(db, args.round_id, manifest)
    omissions.update(incompatible)
    from importlib.metadata import distributions
    spec = json.dumps(dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          policy=__import__("adaptive_policy").POLICY_VERSION + (
                              "+" + probe["version"] if probe else ""), baseline=hashlib.sha256((result/"result.csv").read_bytes()).hexdigest(),
                          input=str(args.input.resolve()), manifest=manifest, sample=args.small_per_file,
                          machine=platform.platform(), host=platform.node(), cpu=platform.processor(),
                          packages=sorted((x.metadata.get("Name") or "", x.version) for x in distributions()),
                          python=sys.version, workers=1, batch=1, repeats=2,
                          warmup="once per page size per repeat",
                          **({"probe": probe} if probe else {})), sort_keys=True)
    db.execute("INSERT OR IGNORE INTO metadata VALUES (?)", (spec,))
    db.commit()
    (args.output/"experiment.json").write_text(spec, encoding="utf-8")

    datasets, runtimes = {}, {}
    start = round_state.started_ns
    for filename, info in manifest.items():
        path = args.input/filename
        with path.open("rb") as file:
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.read(8 * 2**20), b""):
                digest.update(chunk)
            if digest.hexdigest() != info["sha256"]:
                raise ValueError(f"Data hash mismatch: {path}")
        pages = Pages(path, info["layout"])
        dataset = dataset_id(filename)
        datasets[dataset] = pages
        routes = discover_routes(root/"benchmark/compressors", execution_device="declared", dtype=pages.dtype)
        for key, row in candidates.items():
            name = key[1]
            if key[0] != dataset:
                continue
            try:
                route = routes[name]
                if route.backend_id != row["frame_format"]:
                    raise ValueError(f"Frame format {route.backend_id} differs from baseline")
                if (len(pages), pages.block_bytes, str(pages.tokens), pages.page_format) != (
                        int(row["blocks"]), int(row["block_bytes"]), row["page_tokens"], row["page_format"]):
                    raise ValueError("Page geometry differs from baseline")
                if not route.mode.startswith("CPU-"):
                    raise ValueError("No CPU encoder")
                runtime = CPUBackend(route)
                raw = pages[0]
                runtime.setup(raw)
                frame = runtime.finish_encode(runtime.encode(raw), len(raw))
                if runtime.cpu_decoder()(frame, len(raw)) != raw:
                    raise ValueError("Raw smoke check failed")
                runtimes[key] = runtime
            except Exception as exc:
                omissions["/".join((*key, "CPU-CPU"))] = f"{type(exc).__name__}: {exc}"
        print("VERIFIED", filename, "pages", len(pages), flush=True)

    usable = {name for _, name in runtimes if all(key in runtimes for key in candidates if key[1] == name)}
    rows = {key: row for key, row in candidates.items() if key[1] in usable}
    base = []
    for name in CLASSICS + tuple(sorted(usable)):
        if name in usable and name.split(":")[0] not in {n.split(":")[0] for n in base}:
            base.append(name)
        if len(base) == 5:
            break
    if not base:
        raise RuntimeError(f"No compatible codec families available")
    (args.output/"plan.json").write_text(json.dumps(dict(base=base, families=CONFIGS,
        nonbase=sorted(usable-set(base)), omissions=omissions), indent=2), encoding="utf-8")

    points = publish(db, rows, args.output, args.encode_weight, start, omissions)

    def cell(config, codec, scope):
        for dataset, name in rows:
            if name != codec or round_state.measured((dataset, config, codec, scope)):
                continue
            pages = datasets[dataset]
            count = min(len(pages), args.small_per_file)
            indices = range(len(pages)) if scope == "full" else [
                i*(len(pages)-1)//max(1, count-1) for i in range(count)]
            try:
                tick = time.perf_counter()
                if scope == "small":
                    from measurement_worker import sampled_measure, sample_groups
                    item = sampled_measure(
                        lambda selection: measure(pages, runtimes[dataset, codec], config, selection),
                        sample_groups(len(pages), args.small_per_file))
                else:
                    item = measure(pages, runtimes[dataset, codec], config, indices)
                item["elapsed_seconds"] = time.perf_counter() - tick
            except Exception as exc:
                item = dict(verify=False, error=f"{type(exc).__name__}: {exc}", traceback=__import__("traceback").format_exc())
            round_state.store((dataset, config, codec, scope), item)
            print(scope, codec, config, dataset, item.get("cr", item.get("error")), flush=True)
            nonlocal points
            points = publish(db, rows, args.output, args.encode_weight, start, omissions)

    from adaptive_policy import run_schedule
    run_schedule(db, rows, base, CONFIGS, args.stage, lambda: points,
                 lambda codec, config, scope: cell(config, codec, scope),
                 get_prediction_points=lambda: round_state.prior_points(points, rows, args.encode_weight, CONFIGS),
                 progress=round_state, ranker=ranker, min_full_tests=args.min_full_tests)


if __name__ == "__main__":
    main()



