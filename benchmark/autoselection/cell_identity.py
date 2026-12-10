"""Per-cell measurement contracts, installation provenance and audit-preserving invalidation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression_framework"))
from input_collection import dataset_id, dataset_filename

import ast
from contextlib import closing
import copy
import hashlib
import json
import platform
import sqlite3
import time

SCHEMA = "autoselection-cell-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def method_contract(folder, config, legacy_ast=False):
    from preprocessing_configs import COMPOSITIONS
    tree = ast.parse((Path(folder) / "autoselect.py").read_text(encoding="utf-8"))
    transform = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "transform")
    if legacy_ast:
        # Python 3.12 adds empty type_params; 3.13 omits empty fields in dumps.
        # Reproduce the saved Python 3.10 representation without dropping type parameters.
        for node in ast.walk(transform):
            if "type_params" in node._fields and not node.type_params:
                node._fields = tuple(name for name in node._fields if name != "type_params")
    dump_options = {"show_empty": True} if legacy_ast and sys.version_info >= (3, 13) else {}
    return dict(config=config, composition=list(COMPOSITIONS[config]) if config in COMPOSITIONS else None,
                implementation=hashlib.sha256(ast.dump(transform, include_attributes=False, **dump_options).encode()).hexdigest())



def measurement_contract(folder, route, codec=None):
    selected = {"autoselect.py": {"measure"}} if route == "CPU-CPU" else {
        "autoselect_gpu.py": {"measure", "batch_sizes"}}
    selected["measurement_worker.py"] = {"sample_groups", "sampled_measure", "worker"}
    if codec == "splitzip" and route != "CPU-CPU":
        selected["memory_decode.py"] = {"MemoryDecoder"}
    class CodecHook(ast.NodeTransformer):
        def visit_If(self, node):
            test = ast.parse('request["codec"] == "splitzip"', mode="eval").body
            if ast.dump(node.test, include_attributes=False) == ast.dump(test, include_attributes=False):
                return self.generic_visit(node) if codec == "splitzip" else None
            return self.generic_visit(node)
    result = {}
    for name, functions in selected.items():
        tree = CodecHook().visit(ast.parse((Path(folder) / name).read_text(encoding="utf-8")))
        result[name] = [ast.dump(node, include_attributes=False) for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in functions]
    return digest(result)

def baseline_contract(baseline, row):
    from baseline_config import job_path
    job = job_path(Path(baseline), row["job_fingerprint"])
    record = json.loads(job.read_text(encoding="utf-8"))
    # Numerical raw measurements and report paths never affect compatibility.
    keys = ("dataset", "execution_path", "frame_format", "page_format", "storage_dtype",
            "layout", "page_tokens", "block_bytes", "blocks", "cpu_encode_threads",
            "encode_batch_blocks", "decode_batch_blocks", "decode_batch_kind", "timing_version",
            "encode_timing_scope", "decode_timing_scope")
    contract = {key: row.get(key) for key in keys}
    contract["input_sha256"] = record["input_sha256"]
    contract["layers"] = record.get("measurement_layers") or {
        key: record.get(key) for key in ("installation", "source", "framework", "environment", "options")}
    return contract


def comparable(identity, scope):
    """Identity used to decide whether a stored cell can be reused.

    Small-slice cells only order candidates: their throughput is a heuristic
    input, and every round re-measures the full-slice cells that publish numbers.
    The scheduling context (GPU assignment, concurrency limits) is still recorded
    in the identity but no longer invalidates a sample by itself. Full-slice cells
    keep the strict contract because their values are reported.
    """
    if scope != "small" or not isinstance(identity, dict):
        return identity
    value = dict(identity)
    value.pop("scheduling", None)
    return value


def reconcile(database, expected, configs=None):
    database.execute("CREATE TABLE IF NOT EXISTS cell_identity(dataset,config,codec,scope,identity TEXT,"
                     "PRIMARY KEY(dataset,config,codec,scope))")
    database.execute("CREATE TABLE IF NOT EXISTS invalidated_cells(dataset,config,codec,scope,value,when_ns,"
                     "identity,reason,invalidated_ns)")
    counts = dict(reused=0, invalidated=0, failed=0)
    identities = {tuple(row[:4]): row[4] for row in database.execute("SELECT * FROM cell_identity")}
    records = database.execute("SELECT * FROM results").fetchall()
    reused = set()
    with database:
        for record in records:
            key = tuple(record[:4])
            if configs is not None and key[1] not in configs:
                continue
            old = identities.get(key)
            new = expected.get(key)
            success = json.loads(record[4]).get("verify", False)
            if success and old is not None and new is not None and \
                    comparable(json.loads(old), key[3]) == comparable(new, key[3]):
                counts["reused"] += 1
                reused.add(key)
                continue
            reason = "failed measurement" if not success else "missing identity" if old is None else "contract changed"
            database.execute("INSERT INTO invalidated_cells VALUES (?,?,?,?,?,?,?,?,?)",
                             (*record, old, reason, time.time_ns()))
            database.execute("DELETE FROM results WHERE dataset=? AND config=? AND codec=? AND scope=?", key)
            counts["failed" if not success else "invalidated"] += 1
        for key, identity in expected.items():
            if key in reused:
                # Keep the contract of the measurement that produced the value.
                continue
            database.execute("INSERT OR REPLACE INTO cell_identity VALUES (?,?,?,?,?)",
                             (*key, json.dumps(identity, sort_keys=True)))
        # Scheduling decisions depend on the current measurements and baseline.
        database.execute("DELETE FROM schedule")
    return counts


def prepare(database, args, manifest, rows, route_name, configs):
    from benchmark_routes import discover_routes
    from codec_manager import identity
    from measurement_identity import portable_installation, stage_sources, semantic_digest
    root = args.benchmark.resolve()
    framework = root / "benchmark/compression_framework"
    expected, provenance, failures = {}, {}, {}
    sampling = getattr(args, "sample", getattr(args, "small_per_file", 8))
    for (dataset, codec), row in rows.items():
        spec = manifest[dataset_filename(dataset)]
        try:
            routes = discover_routes(root / "benchmark/compressors", execution_device="declared",
                                     dtype=row["storage_dtype"])
            route = copy.copy(routes[codec])
            route.options = dict(route.options, execution_path=route_name)
            installed = identity(codec, gpu=route_name != "CPU-CPU", enforce=True,
                                 directory=root / "benchmark/compressors")
            from baseline_config import job_path
            record = json.loads(job_path(args.baseline, row["job_fingerprint"]).read_text())
            # Compare selected runtime distributions and native artifacts to the raw baseline.
            from measurement_identity import portable_installation
            baseline_install = portable_installation(record["installation"])
            current_install = portable_installation(installed)
            if baseline_install.get("revision") != current_install.get("revision"):
                raise ValueError("Raw baseline upstream revision differs")
            for key in ("artifacts", "distributions", "imports"):
                old = baseline_install.get(key, {})
                for name, value in current_install.get(key, {}).items():
                    if old.get(name) != value:
                        raise ValueError("Raw baseline installation differs: " + key + "/" + name)
            sources = dict(encode=stage_sources(root, route, "encode"),
                           decode=stage_sources(root, route, "decode"),
                           pages=semantic_digest(framework / "kv_pages.py"),
                           timing=semantic_digest(framework / "codec_timing.py"))
            layers = record.get("measurement_layers", {})
            for stage in ("encode", "decode"):
                baseline_sources = layers.get(stage, {}).get("source", {})
                if any(baseline_sources.get(name) != value for name, value in sources[stage].items()):
                    raise ValueError("Raw baseline implementation differs: " + stage)
            if layers.get("data", {}).get("implementation") != sources["pages"]:
                raise ValueError("Raw baseline paging implementation differs")
            import torch
            import numpy
            machine = dict(host=platform.node(), system=platform.platform(), processor=platform.processor(),
                           python=sys.version, torch=torch.__version__, numpy=numpy.__version__)
            for key in ("python", "torch"):
                if record["environment"].get(key) != machine[key]:
                    raise ValueError("Raw baseline runtime differs: " + key)
            if route_name != "CPU-CPU":
                import torch
                device = torch.cuda.get_device_properties(0)
                machine.update(gpu=device.name, capability=list(torch.cuda.get_device_capability(0)),
                               vram=device.total_memory, cuda=torch.version.cuda)
            provenance[dataset + "/" + codec] = installed
            base = baseline_contract(args.baseline, row)
            for config in configs:
                for scope in ("small", "full"):
                    expected[dataset, config, codec, scope] = dict(
                        schema=SCHEMA, baseline=base, installation=current_install, sources=sources,
                        machine=machine, preprocessing=method_contract(Path(__file__).parent, config),
                        measurement=measurement_contract(Path(__file__).parent, route_name, codec),
                        sampling=dict(scope=scope, count=sampling if scope == "small" else None,
                                      version="stratified-four-groups-v1"), repeats=2)
                    if codec == "splitzip" and route_name != "CPU-CPU":
                        expected[dataset, config, codec, scope]["memory_policy"] = "synchronized-warmup-release-v1"
                    import os
                    scheduling = os.environ.get("KVCOMPBENCH_TABLE_SCHEDULER")
                    if scheduling:
                        expected[dataset, config, codec, scope]["scheduling"] = json.loads(scheduling)
        except Exception as error:
            failures[dataset + "/" + codec] = f"{type(error).__name__}: {error}"
    counts = reconcile(database, expected, configs)
    allowed = {(dataset, codec) for dataset, config, codec, scope in expected}
    rows = {key: value for key, value in rows.items() if key in allowed}
    payload = dict(schema=SCHEMA, counts=counts, omissions=failures, installations=provenance)
    (args.output / "reuse-audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("CELL_REUSE", json.dumps(counts), "incompatible_codecs", len(failures), flush=True)
    if not rows:
        raise ValueError("No compatible installed codecs. See reuse-audit.json and kvbench.py doctor.")
    return rows, failures


def check_report(run_dir, baseline):
    """Reject successful results whose baseline/method identities cannot be established."""
    rows = {}
    import csv
    with (Path(baseline) / "result.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            rows[row["dataset"], row["execution_path"], row["codec"]] = row
    # Baseline and method contracts only depend on the codec row and config name.
    contracts = {}
    methods = {}
    folder = Path(__file__).parent
    def baseline_identity(dataset, route, codec, row):
        key = dataset, route, codec
        if key not in contracts:
            contracts[key] = baseline_contract(baseline, row)
        return contracts[key]
    def method(config, legacy=False):
        key = config, legacy
        if key not in methods:
            methods[key] = method_contract(folder, config, legacy_ast=legacy)
        return methods[key]
    for table in Path(run_dir).glob("*/*/table.json"):
        route, dataset = table.parent.parent.name, table.parent.name
        path = table.with_name("progress.sqlite")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
            try:
                identities = {tuple(r[:4]): json.loads(r[4]) for r in database.execute("SELECT * FROM cell_identity")}
            except sqlite3.OperationalError as error:
                raise ValueError(f"Legacy results have no cell identities: {table.parent}") from error
        for item in json.loads(table.read_text(encoding="utf-8"))["measurements"]:
            if not item.get("verify"):
                continue
            row = rows.get((dataset, route, item["codec"]))
            key = dataset, item["config"], item["codec"], item["scope"]
            saved = identities.get(key)
            if row is None or saved is None or saved["baseline"] != baseline_identity(dataset, route, item["codec"], row):
                raise ValueError(f"Baseline changed for {key}; run autoselect to validate and supplement")
            current = method(item["config"])
            if saved["preprocessing"] != current:
                if saved["preprocessing"] != method(item["config"], legacy=True):
                    raise ValueError(f"Preprocessing changed for {key}; run autoselect first")
