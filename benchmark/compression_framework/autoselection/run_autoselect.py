"""Run AutoSelection routes from a parameter.txt file."""
import argparse
import configparser
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROUTES = {"CPU-CPU", "CPU-GPU", "GPU-GPU"}
from preprocessing_configs import CONFIGS as ALL_CONFIGS
METHODS = tuple(ALL_CONFIGS)


DATASETS = {f"{model}_{dtype}" for model in ("deepseek", "qwen")
            for dtype in ("bf16", "fp8_e4m3fn", "fp8_e5m2")}


def run_route(route, dataset, methods, args):
    import autoselect

    for name in tuple(autoselect.CONFIGS):
        if name not in methods:
            del autoselect.CONFIGS[name]
    module = autoselect if route == "CPU-CPU" else importlib.import_module("autoselect_gpu")
    sys.argv = [module.__file__, *args]
    module.main(dataset=dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=Path, nargs="?", default=Path(__file__).with_name("parameters.txt"))
    args = parser.parse_args()
    config = configparser.ConfigParser(interpolation=None)
    filename = args.parameters.resolve()
    with filename.open(encoding="utf-8-sig") as handle:
        config.read_file(handle)
    run = config["run"]

    def selection(key, allowed, normalize):
        values = [normalize(item.strip()) for item in run[key].split(",")]
        if len(set(values)) != len(values) or any(value not in allowed for value in values):
            parser.error(f"Invalid {key}: {run[key]}. Available: {', '.join(sorted(allowed))}")
        return values

    routes = selection("paths", ROUTES, str.upper)
    baseline_settings = configparser.ConfigParser(interpolation=None)
    with (filename.parent / run["baseline"] / "settings-run.ini").open(encoding="utf-8-sig") as handle:
        baseline_settings.read_file(handle)
    allowed_datasets = {Path(name).stem for name in baseline_settings["benchmark_datasets"]}
    datasets = selection("datasets", allowed_datasets, str.lower)
    methods = selection("methods", METHODS, str.lower)
    stage = run.get("stage", "A").upper()
    if stage not in ("A", "B", "C"):
        parser.error("stage must be A, B, or C")
    sample = run.getint("small_per_file", 8)
    weight = run.getfloat("encode_weight", 0.5)
    if sample < 1 or not 0 <= weight <= 1:
        parser.error("small_per_file must be positive and encode_weight must be between 0 and 1")

    def path(key):
        return (filename.parent / run[key]).resolve()

    benchmark, inputs, output = (path(key) for key in ("benchmark", "input", "output"))
    if not benchmark.is_dir() or not inputs.is_dir():
        parser.error("benchmark and input must point to existing directories")
    script = str(Path(__file__).resolve())
    baseline = path("baseline")
    if not all((baseline / name).is_file() for name in ("settings-run.ini", "result.csv")):
        parser.error("baseline must contain settings-run.ini and result.csv")
    device = run.get("cuda_visible_devices", "").strip()
    failed = []
    missing = [dataset for dataset in datasets if not (inputs / (dataset + ".pt")).is_file()]
    if missing:
        parser.error(f"Missing input files: {', '.join(missing)}")
    for route, dataset in ((route, dataset) for route in routes for dataset in datasets):
        target = output / route / dataset
        target.mkdir(parents=True, exist_ok=True)
        identity = target / "parameters.json"
        recipe = dict(methods=sorted(methods), route=route, dataset=dataset, benchmark=str(benchmark),
                      input=str(inputs), baseline=str(baseline), small_per_file=sample, encode_weight=weight)
        if route != "CPU-CPU":
            recipe["cuda_visible_devices"] = device or os.environ.get("CUDA_VISIBLE_DEVICES", "")
        identity.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        sample_flag = "--small-per-file" if route == "CPU-CPU" else "--sample"
        route_args = ["--benchmark", str(benchmark), "--input", str(inputs), "--output", str(target),
                      "--baseline", str(baseline), "--stage", stage, sample_flag, str(sample), "--encode-weight", str(weight)]
        if route != "CPU-CPU":
            route_args += ["--path", route]
        print(f"START {route} {dataset} stage {stage}", flush=True)
        env = os.environ.copy()
        if route != "CPU-CPU" and device:
            env["CUDA_VISIBLE_DEVICES"] = device
        status = subprocess.run([sys.executable, "-B", script, "--worker", route, dataset,
                                 json.dumps(methods), *route_args], check=False, env=env).returncode
        print(f"EXIT {route} {dataset} {status}", flush=True)
        if status:
            failed.append((route, dataset))
    return int(bool(failed))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run_route(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5:])
    else:
        raise SystemExit(main())


