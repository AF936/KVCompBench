"""Run AutoSelection routes from the unified benchmark settings."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression_framework"))
from input_collection import dataset_id, dataset_filename

import argparse
import configparser
import importlib
import json
import os
import subprocess

ROUTES = {"CPU-CPU", "CPU-GPU", "GPU-GPU"}
from preprocessing_configs import CONFIGS as ALL_CONFIGS
METHODS = tuple(ALL_CONFIGS)


DATASETS = {f"{model}_{dtype}" for model in ("deepseek", "qwen")
            for dtype in ("bf16", "fp8_e4m3fn", "fp8_e5m2")}


def run_route(route, dataset, methods, args):
    from table_scheduler import worker_context
    worker_context()
    import autoselect

    for name in tuple(autoselect.CONFIGS):
        if name not in methods:
            del autoselect.CONFIGS[name]
    module = autoselect if route == "CPU-CPU" else importlib.import_module("autoselect_gpu")
    sys.argv = [module.__file__, *args]
    module.main(dataset=dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path, nargs="?", default=Path(__file__).resolve().parents[1]/"settings.txt")
    args = parser.parse_args()
    config = configparser.ConfigParser(interpolation=None);config.optionxform=str
    filename = args.settings.resolve()
    with filename.open(encoding="utf-8-sig") as handle:
        config.read_file(handle)
    from experiment_config import auto_configuration
    if config.has_section("run"):
        parser.error("parameters.txt is retired; use benchmark/settings.txt")
    values, scheduler = auto_configuration(config, Path(__file__).resolve().parents[2])
    config["run"] = values
    config["scheduler"] = scheduler
    run = config["run"]

    def selection(key, allowed, normalize):
        values = [normalize(item.strip()) for item in run[key].split(",")]
        if len(set(values)) != len(values) or any(value not in allowed for value in values):
            parser.error(f"Invalid {key}: {run[key]}. Available: {', '.join(sorted(allowed))}")
        return values

    routes = selection("paths", ROUTES, str.upper)
    baseline_settings = configparser.ConfigParser(interpolation=None);baseline_settings.optionxform=str
    with (Path(run["baseline"]) / "settings-run.ini").open(encoding="utf-8-sig") as handle:
        baseline_settings.read_file(handle)
    allowed_datasets = {dataset_id(name) for name in baseline_settings["benchmark_datasets"]}
    datasets = selection("datasets", allowed_datasets, lambda value: value)
    methods = selection("methods", METHODS, str.lower)
    stage = run.get("stage", "A").upper()
    if stage not in ("A", "B", "C"):
        parser.error("stage must be A, B, or C")
    sample = run.getint("small_per_file", 8)
    weight = run.getfloat("encode_weight", 0.5)
    if sample < 1 or not 0 <= weight <= 1:
        parser.error("small_per_file must be positive and encode_weight must be between 0 and 1")
    probe_first = run.getboolean("probe_first", fallback=False)
    probe_calibration = (run.get("probe_calibration", "auto") or "auto").strip().lower()
    min_full_tests = run.getint("min_full_tests", 5)
    if probe_calibration not in ("auto", "none", "file"):
        parser.error("probe_calibration must be auto, none or file")
    if min_full_tests < 1:
        parser.error("min_full_tests must be positive")
    calibration_file = None
    if (run.get("probe_calibration_file", "") or "").strip():
        calibration_file = Path(run.get("probe_calibration_file")).expanduser()
        if not calibration_file.is_absolute():
            calibration_file = Path(__file__).resolve().parents[2] / calibration_file
    if probe_calibration == "file" and (calibration_file is None or not calibration_file.is_file()):
        parser.error("probe_calibration_file must point to an existing file when probe_calibration is file")

    def path(key):
        return Path(run[key]).resolve()

    benchmark, inputs, output = (path(key) for key in ("benchmark", "input", "output"))
    if not benchmark.is_dir() or not inputs.is_dir():
        parser.error("benchmark and input must point to existing directories")
    script = str(Path(__file__).resolve())
    baseline = path("baseline")
    if not all((baseline / name).is_file() for name in ("settings-run.ini", "result.csv")):
        parser.error("baseline must contain settings-run.ini and result.csv")
    device = run.get("cuda_visible_devices", "").strip()
    missing = [dataset for dataset in datasets if not (inputs / (dataset_filename(dataset))).is_file()]
    if missing:
        parser.error(f"Missing input files: {', '.join(missing)}")
    jobs = []
    for route, dataset in ((route, dataset) for route in routes for dataset in datasets):
        target = output / route / dataset
        recipe = dict(methods=sorted(methods), route=route, dataset=dataset, benchmark=str(benchmark),
                      input=str(inputs), baseline=str(baseline), small_per_file=sample, encode_weight=weight,
                      probe_first=probe_first, probe_calibration=probe_calibration,
                      probe_calibration_file=str(calibration_file or ""), min_full_tests=min_full_tests)
        if route != "CPU-CPU":
            recipe["cuda_visible_devices"] = device or os.environ.get("CUDA_VISIBLE_DEVICES", "")
        sample_flag = "--small-per-file" if route == "CPU-CPU" else "--sample"
        route_args = ["--benchmark", str(benchmark), "--input", str(inputs), "--output", str(target),
                      "--baseline", str(baseline), "--stage", stage, sample_flag, str(sample), "--encode-weight", str(weight),
                      "--probe-calibration", probe_calibration, "--min-full-tests", str(min_full_tests)]
        if probe_first:
            route_args.append("--probe-first")
        if calibration_file is not None:
            route_args += ["--probe-calibration-file", str(calibration_file)]
        if route != "CPU-CPU":
            route_args += ["--path", route]
        jobs.append(dict(route=route, dataset=dataset, target=target, recipe=recipe,
                         command=[sys.executable, "-B", script, "--worker", route, dataset,
                                  json.dumps(methods), *route_args]))
    from table_scheduler import output_lock, resources, run as parallel_run
    with output_lock(output):
        from round_state import select_round, finish_round
        identifier = select_round(output.parent, run.get("round_mode", "new").strip(),
                                  run.get("round_id", ""))
        for job in jobs:
            job["recipe"]["round_id"] = identifier
            job["command"] += ["--round-id", identifier]
        print("ROUND", identifier, run.get("round_mode", "new"), flush=True)
        if config.getboolean("scheduler", "enabled", fallback=False):
            threads = baseline_settings.getint("benchmark", "cpu_encode_threads", fallback=1)
            plan = resources(config, jobs, threads, device or os.environ.get("CUDA_VISIBLE_DEVICES"))
            code = parallel_run(jobs, plan, output)
            finish_round(output.parent, identifier, code)
            return code
        failed = []
        for job in jobs:
            route, dataset = job["route"], job["dataset"]
            target = job["target"]
            target.mkdir(parents=True, exist_ok=True)
            (target / "parameters.json").write_text(json.dumps(job["recipe"], indent=2), encoding="utf-8")
            print(f"START {route} {dataset} stage {stage}", flush=True)
            env = os.environ.copy()
            if route != "CPU-CPU" and device:
                env["CUDA_VISIBLE_DEVICES"] = device
            status = subprocess.run(job["command"], check=False, env=env).returncode
            print(f"EXIT {route} {dataset} {status}", flush=True)
            if status:
                failed.append((route, dataset))
        code = int(bool(failed))
        finish_round(output.parent, identifier, code)
        return code


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run_route(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5:])
    else:
        raise SystemExit(main())


