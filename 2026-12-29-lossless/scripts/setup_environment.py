#!/usr/bin/env python3
"""Create a project-local KVCompBench environment without system changes."""
from __future__ import annotations

import argparse
import configparser
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "benchmark" / "environments" / "rtx5090-3060-cuda13.json"
PACKAGES = ROOT / "benchmark" / "compressors"

PRESETS = {
    "core": ("identity", "gzip", "zlib", "bz2", "lzma"),
    # Packages used by show/M05-CODE-05-prefill-RTX5090-raw/results.json.
    "rtx5090": (
        "identity", "bz2", "gzip", "zlib", "zstd", "lz4", "snappy",
        "openzl", "nvcomp", "lc", "lc_search", "loomkv_repro", "splitzip",
    ),
}


def run(command: list[str], *, capture: bool = False, timeout: int | None = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        timeout=timeout,
        check=False,
    )


def package_inventory() -> dict[str, dict]:
    packages = {}
    for folder in sorted(PACKAGES.iterdir()):
        manifest = folder / "install.json"
        if not manifest.is_file():
            continue
        value = json.loads(manifest.read_text(encoding="utf-8"))
        packages[folder.name] = value
    return packages


def nvidia_driver() -> str | None:
    if os.name == "nt" or platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        return None
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    result = run(
        [executable, "--query-gpu=driver_version", "--format=csv,noheader"],
        capture=True,
        timeout=20,
    )
    if result.returncode != 0:
        return None
    versions = sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})
    return ", ".join(versions) if versions else None


def current_platform_id() -> str:
    machine = platform.machine().lower()
    return platform.system().lower() + "-" + {"amd64": "x86_64"}.get(machine, machine)


def choose_profile(requested: str) -> tuple[str, str | None]:
    driver = nvidia_driver()
    if requested == "cuda13":
        if os.name == "nt" or platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
            raise SystemExit(
                "The managed CUDA 13 environment supports Linux x86-64 only. "
                "On Windows, run this script inside WSL2; otherwise choose --profile cpu."
            )
        if not driver:
            raise SystemExit(
                "--profile cuda13 requires an NVIDIA driver visible through nvidia-smi. "
                "Install/update the driver first, or choose --profile cpu."
            )
        return "cuda13", driver
    if requested == "cpu":
        return "cpu", driver
    return ("cuda13", driver) if driver else ("cpu", None)


def choose_preset(requested: str, profile: str) -> tuple[str, ...]:
    if requested == "auto":
        requested = "rtx5090" if profile == "cuda13" else ("cpu" if platform.system() == "Linux" else "core")
    if requested in PRESETS:
        return PRESETS[requested]
    inventory = package_inventory()
    platform_id = current_platform_id()

    def supported(name: str, value: dict) -> bool:
        platforms = value.get("platforms")
        return profile == "cuda13" or (not value.get("gpu_only")
                                       and (not platforms or platform_id in platforms))

    if requested == "cpu":
        names = tuple(name for name, value in inventory.items()
                      if supported(name, value) and not value.get("gpu_only"))
    elif requested == "full":
        names = tuple(name for name, value in inventory.items()
                      if supported(name, value))
    else:
        raise SystemExit("Unknown preset: " + requested)
    if not names:
        raise SystemExit("The selected preset contains no installable packages")
    return names


def check_venv_support() -> None:
    result = run([sys.executable, "-m", "venv", "--help"], capture=True, timeout=60)
    if result.returncode:
        raise SystemExit(
            "Python venv support is missing. On Ubuntu install the matching python3-venv package."
        )


def environment_name(settings: Path) -> str:
    configuration = configparser.ConfigParser(interpolation=None)
    configuration.optionxform = str
    if not configuration.read(settings, encoding="utf-8"):
        raise SystemExit("Setup did not create benchmark/settings.txt")
    return configuration.get("environment", "name")


def inspect_environment(name: str, profile: str, driver: str | None) -> None:
    executable = ROOT / ".venvs" / name / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not executable.is_file():
        raise SystemExit("Installed environment is missing: " + str(executable))
    code = (
        "import json,platform,torch,numpy;"
        "print(json.dumps({"
        "'python':platform.python_version(),"
        "'torch':torch.__version__,"
        "'torch_cuda':torch.version.cuda,"
        "'cuda_available':torch.cuda.is_available(),"
        "'numpy':numpy.__version__"
        "}))"
    )
    result = run([str(executable), "-c", code], capture=True, timeout=120)
    if result.returncode:
        raise SystemExit("Environment health check failed:\n" + (result.stderr or result.stdout))
    observed = json.loads(result.stdout)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    expected = reference["packages"]

    print("Environment ready: " + str(executable))
    print("Profile: " + profile + (" (NVIDIA driver " + driver + ")" if driver else ""))
    print(
        "Runtime: Python {python}, PyTorch {torch}, CUDA {torch_cuda}, NumPy {numpy}".format(
            **observed
        )
    )
    print("CUDA available: " + str(observed["cuda_available"]).lower())

    differences = []
    for key in ("torch", "numpy"):
        if observed[key] != expected[key]:
            differences.append(f"{key}: {observed[key]} (3060 reference {expected[key]})")
    if profile == "cuda13" and not observed["cuda_available"]:
        differences.append("PyTorch cannot access CUDA; check the NVIDIA driver and run diagnostics")
    if differences:
        print("Reference differences:")
        for item in differences:
            print("  - " + item)
    else:
        print("PyTorch and NumPy match the 3060 reference.")
    if observed["python"] != reference["python"]:
        print(
            "Python version differs from the 3060 reference "
            f"({observed['python']} vs {reference['python']}); supported, but timing is not guaranteed to match."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("auto", "cpu", "cuda13"), default="auto")
    parser.add_argument("--preset", choices=("auto", "core", "cpu", "rtx5090", "full"), default="auto")
    parser.add_argument("--codecs", help="Explicit comma-separated codec/package override")
    parser.add_argument("--env", help="Explicit project-local environment name")
    parser.add_argument("--plan", action="store_true", help="Show the installation plan without changing files")
    args = parser.parse_args()

    check_venv_support()
    profile, driver = choose_profile(args.profile)
    packages = tuple(args.codecs.split(",")) if args.codecs else choose_preset(args.preset, profile)
    if any(not name.strip() for name in packages):
        raise SystemExit("--codecs must contain nonempty names")
    inventory = package_inventory()
    gpu_only = [name.strip() for name in packages
                if name.strip() in inventory and inventory[name.strip()].get("gpu_only")]
    if profile != "cuda13" and gpu_only:
        raise SystemExit("These packages require --profile cuda13: " + ", ".join(gpu_only))
    selection = ",".join(name.strip() for name in packages)

    print("KVCompBench project environment")
    print("Project: " + str(ROOT))
    print("Profile: " + profile + (" (NVIDIA driver " + driver + ")" if driver else " (CPU only)"))
    print("Packages: " + selection)
    if profile == "cuda13":
        print("Managed runtime: PyTorch 2.9.1+cu130, CUDA 13.0, NumPy 2.2.6")
    else:
        print("Managed runtime: PyTorch 2.9.1 CPU, NumPy 2.2.6")

    command = [
        sys.executable, "-B", str(ROOT / "kvbench.py"), "setup",
        "--codecs", selection, "--device", profile,
    ]
    if args.env:
        command += ["--env", args.env]
    if args.plan:
        command.append("--plan")
    # The installer gives each download/build command its own finite timeout.
    # Its aggregate wall time can legitimately exceed one minute on a fresh clone.
    result = run(command, timeout=3600)
    if result.returncode:
        raise SystemExit(result.returncode)
    if not args.plan:
        inspect_environment(environment_name(ROOT / "benchmark" / "settings.txt"), profile, driver)
        print("Next: put inputs under benchmark/input/ and follow README.md.")


if __name__ == "__main__":
    main()
