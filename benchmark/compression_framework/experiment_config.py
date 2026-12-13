"""Project-root paths and AutoSelection settings from one INI configuration."""
from input_collection import dataset_id
import configparser
from pathlib import Path


def load_settings(filename):
    config = configparser.ConfigParser(interpolation=None);config.optionxform=str
    with Path(filename).open(encoding="utf-8-sig") as handle:
        config.read_file(handle)
    return config


def configured_path(config, root, key, fallback):
    value = Path(config.get("paths", key, fallback=fallback)).expanduser()
    return (value if value.is_absolute() else Path(root) / value).resolve()


def auto_configuration(config, root):
    baseline = Path(config.get("autoselection", "baseline", fallback=config.get(
        "paths", "raw_output", fallback="benchmark/output/raw/latest")))
    baseline = (baseline if baseline.is_absolute() else Path(root) / baseline).resolve()
    inputs = configured_path(config, root, "input", "benchmark/input")
    output = configured_path(config, root, "auto_output", "benchmark/output/auto/latest")
    run = dict(benchmark=str(Path(root).resolve()), baseline=str(baseline), input=str(inputs),
               output=str(output / "run"), paths="GPU-GPU,CPU-GPU,CPU-CPU", stage="C", methods="bitplanes,bytesplit,delta,xor",
               small_per_file="8", encode_weight="0.5", round_mode="new", round_id="",
               cuda_visible_devices="", probe_first="false", probe_calibration="auto",
               probe_calibration_file="", min_full_tests="5")
    section = config["autoselection"] if config.has_section("autoselection") else {}
    for key in ("datasets", "paths", "methods", "stage", "encode_weight", "round_mode", "round_id",
                "cuda_visible_devices", "probe_first", "probe_calibration", "probe_calibration_file",
                "min_full_tests"):
        if key in section:
            run[key] = section[key]
    run["small_per_file"] = section.get("sample_pages", "8")
    if not run.get("datasets"):
        raw = load_settings(baseline / "settings-run.ini")
        run["datasets"] = ",".join(dataset_id(n) for n in raw["benchmark_datasets"])
    scheduler = dict(config["autoselection.scheduler"]) if config.has_section("autoselection.scheduler") else {}
    return run, scheduler
