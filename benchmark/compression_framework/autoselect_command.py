"""KVCompBench AutoSelection command using the configured managed interpreter."""
import configparser
import json
from pathlib import Path
import subprocess
import sys


def run(args, root, interpreter, environment, config_path):
    baseline = config_path(args.baseline).resolve()
    settings = config_path(args.settings) if args.settings else baseline / "settings-run.ini"
    python = interpreter(settings)
    config = configparser.ConfigParser(interpolation=None)
    with (baseline / "settings-run.ini").open(encoding="utf-8-sig") as handle:
        config.read_file(handle)
    datasets = args.datasets or ",".join(Path(name).stem for name in config["benchmark_datasets"]
                                         if name.endswith("bf16.pt"))
    if not datasets:
        raise ValueError("Specify --datasets when the baseline has no BF16 data")
    inputs = config_path(args.input).resolve() if args.input else root / "benchmark/input"
    output = config_path(args.output).resolve() if args.output else baseline / "autoselection/run"
    code = root / "benchmark/compression_framework/autoselection"
    sys.path.insert(0, str(code))
    from preprocessing_configs import CONFIGS
    methods = args.methods or ", ".join(CONFIGS)
    run = dict(benchmark=str(root), baseline=str(baseline), input=str(inputs),
               output=str(output), datasets=datasets, paths=args.paths, methods=methods,
               stage=args.stage, small_per_file=str(args.sample), encode_weight=str(args.encode_weight),
               cuda_visible_devices=args.gpu or "")
    if args.plan:
        print(json.dumps(dict(python=str(python), settings=str(settings), run=run), indent=2))
        return 0
    directory = output.parent
    directory.mkdir(parents=True, exist_ok=True)
    import os
    lock = (directory / ".autoselection.lock").open("a+")
    try:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write("0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lock.close()
        raise RuntimeError("An AutoSelection task already owns this output directory") from error
    parameters = directory / "parameters.txt"
    contents = configparser.ConfigParser(interpolation=None)
    contents["run"] = run
    with parameters.open("w", encoding="utf-8") as handle:
        contents.write(handle)
    result = subprocess.run([str(python), "-B", str(code / "run_autoselect.py"), str(parameters)],
                            cwd=root, env=environment(settings), check=False)
    if result.returncode:
        raise RuntimeError(f"AutoSelection workers failed with status {result.returncode}")
    subprocess.run([str(python), "-B", str(code / "report.py"), "--baseline", str(baseline),
                    "--run-dir", str(output), "--out", str(directory / "report"),
                    "--encode-weight", str(args.encode_weight)], cwd=root,
                   env=environment(settings), check=True)
    return 0
