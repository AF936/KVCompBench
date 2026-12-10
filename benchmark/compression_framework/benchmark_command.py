"""One benchmark pipeline: native measurement, optional search, one report artifact."""
from input_collection import dataset_id
import csv
import json
from pathlib import Path
import subprocess
import sys

from experiment_config import configured_path, load_settings


def prepare(args, root, config_path):
    config = load_settings(config_path(args.settings))
    for section in ('benchmark', 'paths', 'preprocessing', 'scheduler'):
        if not config.has_section(section):
            config.add_section(section)
    if config.has_section('autoselection'):
        raise ValueError('Replace [autoselection] with [preprocessing]; choose [benchmark] mode = raw or preprocessing')
    mode = args.mode or config.get('benchmark', 'mode', fallback='raw')
    if mode not in ('raw', 'preprocessing'):
        raise ValueError('Invalid benchmark mode: ' + mode)
    config['benchmark']['mode'] = mode
    output = (config_path(str(args.output)).resolve() if args.output else
              configured_path(config, root, 'output', 'benchmark/output/latest'))
    if not output.is_relative_to((root / 'benchmark/output').resolve()):
        raise ValueError('Output must be under benchmark/output')
    if args.input:
        config['paths']['input'] = str(config_path(str(args.input)).resolve())
    datasets = dict(config['benchmark_datasets']) if config.has_section('benchmark_datasets') else {}
    if not datasets:
        from input_formats import discover_inputs
        inputs = configured_path(config, root, 'input', 'benchmark/input')
        datasets = {name: str(config.getint('benchmark', 'block_bytes', fallback=1048576))
                    for name in discover_inputs(inputs)}
        config['benchmark_datasets'] = datasets
    if args.datasets:
        selected = {dataset_id(n.strip()) for n in args.datasets.split(',')}
        unknown = selected - {dataset_id(n) for n in datasets}
        if unknown:
            raise ValueError('Unknown datasets: ' + ', '.join(sorted(unknown)))
        datasets = {n: b for n, b in datasets.items() if dataset_id(n) in selected}
        config['benchmark_datasets'] = datasets
    if not datasets:
        raise ValueError('Configure your input datasets in benchmark/settings.txt; see benchmark/DATASETS.md')
    if args.codecs:
        config['benchmark']['codecs'] = args.codecs
    if args.cpu_only:
        config['benchmark']['execution_device'] = 'cpu'
        config['scheduler']['gpus'] = ''
    if args.gpu:
        config['scheduler']['gpus'] = 'auto'
    for option, key in (('methods', 'methods'), ('paths', 'paths'), ('stage', 'stage'),
                        ('sample', 'sample_pages'), ('encode_weight', 'encode_weight')):
        value = getattr(args, option)
        if value is not None:
            config['preprocessing'][key] = str(value)
    weight = config.getfloat('preprocessing', 'encode_weight', fallback=.5)
    if not 0 <= weight <= 1:
        raise ValueError('encode_weight must be between 0 and 1')
    if args.paths:
        selected_paths = {p.strip() for p in args.paths.split(',')}
        if not selected_paths <= {'CPU-CPU','CPU-GPU','GPU-GPU','GPU-CPU'} or not all(selected_paths):
            raise ValueError('Invalid execution paths')
        config['benchmark']['execution_paths'] = ','.join(sorted(selected_paths))
    if args.cpu_only:
        config['benchmark']['execution_paths'] = 'CPU-CPU'
        config['preprocessing']['paths'] = 'CPU-CPU'
    if mode == 'preprocessing':
        sys.path.insert(0, str(root / 'benchmark/autoselection'))
        from preprocessing_configs import CONFIGS
        methods = config.get('preprocessing', 'methods', fallback='bitplanes,bytesplit,delta,xor')
        names = [n.strip() for n in methods.split(',')]
        if len(names) != len(set(names)) or any(n not in CONFIGS for n in names):
            raise ValueError('Invalid preprocessing methods: ' + methods)
        if config.getint('preprocessing', 'sample_pages', fallback=8) < 1:
            raise ValueError('sample_pages must be positive')
        if config.getint('benchmark', 'cpu_encode_threads', fallback=1) != 1:
            raise ValueError('Preprocessing currently requires cpu_encode_threads = 1')
        for name in datasets:
            if config.get('dataset:' + name, 'layout', fallback='') == 'raw_bundle':
                raise ValueError('raw_bundle supports mode raw; preprocessing requires semantic KV pages')
    return config, output, mode, weight


def run(args, root, interpreter, environment, config_path):
    root = Path(root).resolve()
    config, output, mode, weight = prepare(args, root, config_path)
    python = interpreter(config_path(args.settings))
    native = output / 'native'
    search = output / 'preprocessing'
    if args.plan:
        print(json.dumps(dict(mode=mode, python=str(python), output=str(output),
                              datasets=list(config['benchmark_datasets']),
                              stages=['native'] + (['preprocessing'] if mode == 'preprocessing' else []) + ['results.json', 'index.html'],
                              encode_weight=weight), indent=2))
        return 0
    if mode == 'preprocessing':
        from kv_pages import Pages
        inputs = configured_path(config, root, 'input', 'benchmark/input')
        for filename, block in config['benchmark_datasets'].items():
            section = 'dataset:' + filename
            layout = dict(config[section]) if config.has_section(section) else {}
            layout.setdefault('layout', 'auto')
            pages = Pages(inputs/filename, dict(layout, block_bytes=int(block)))
            if getattr(pages, 'raw_only', False) or pages.layout != 'kv':
                raise ValueError(filename + ': preprocessing requires semantic KV pages; use mode raw or configure a single tensor and axes')
            config[section] = {key: str(value) for key, value in pages.config.items() if key != 'block_bytes'}
            del pages
    sys.path.insert(0, str(root / 'benchmark/autoselection'))
    from table_scheduler import output_lock
    env = environment(config_path(args.settings))
    if args.gpu:
        env['CUDA_VISIBLE_DEVICES'] = args.gpu
    # Both modes own the same experiment lock and native resume protocol.
    with output_lock(output / 'pipeline'):
        snapshot = output / 'settings-run.ini'
        config['paths']['raw_output'] = str(native)
        with snapshot.open('w', encoding='utf-8') as handle:
            config.write(handle)
        command = [str(python), '-u', '-B', str(root / 'benchmark/compression_framework/runner.py'),
                   '--settings', str(snapshot), '--output', str(native)]
        if args.cpu_only:
            command.append('--cpu-only')
        if args.validate_only:
            command.append('--validate-only')
        subprocess.run(command, cwd=root, env=env, check=True)
        report = [str(python), '-B', str(root / 'benchmark/autoselection/report.py'),
                  '--baseline', str(native), '--out', str(output), '--encode-weight', str(weight)]
        if mode == 'preprocessing' and not args.validate_only:
            with (native / 'result.csv').open(encoding='utf-8-sig', newline='') as handle:
                rows = list(csv.DictReader(handle))
            routes = {r['execution_path'] for r in rows if r['validation_only'] == 'False'
                      and r['blocks'] == r['verified_blocks']}
            requested = config.get('preprocessing', 'paths', fallback='').strip()
            selected = set(requested.split(',')) if requested else routes & {'CPU-CPU','CPU-GPU','GPU-GPU'}
            selected = {p.strip() for p in selected}
            if not selected or not selected <= routes:
                raise ValueError('Preprocessing routes lack verified native baseline: ' + str(sorted(selected - routes)))
            # Translate only at the internal search boundary; users configure one scheduler.
            config['autoselection'] = dict(config['preprocessing'])
            config['autoselection'].update(baseline=str(native), datasets=','.join(dataset_id(n) for n in config['benchmark_datasets']),
                                          paths=','.join(sorted(selected)))
            config['autoselection.scheduler'] = dict(config['scheduler'])
            config['paths']['auto_output'] = str(search)
            internal = output / 'search-settings.ini'
            with internal.open('w', encoding='utf-8') as handle:
                config.write(handle)
            subprocess.run([str(python), '-u', '-B', str(root / 'benchmark/autoselection/run_autoselect.py'),
                            str(internal)], cwd=root, env=env, check=True)
            report += ['--run-dir', str(search / 'run')]
        else:
            report.append('--raw-only')
        subprocess.run(report, cwd=root, env=env, check=True)
    print('BENCHMARK COMPLETE', output / 'results.json', flush=True)
    return 0
