"""Evaluate AutoSelection coverage, search cost and observed-oracle regret."""
import json
import math
from pathlib import Path


SCHEMA = 'kvcompbench.autoselection-evaluation.v1'


def throughput(point, weight=.5):
    encode = float(point.get('enc') or 0)
    decode = float(point.get('dec') or 0)
    if encode <= 0 or decode <= 0 or not 0 <= weight <= 1:
        return None
    return 1 / (weight / encode + (1 - weight) / decode)


def utility(point, weight=.5):
    speed = throughput(point, weight)
    gain = point.get('normalized_cr')
    if gain is None and point.get('raw_cr'):
        gain = float(point.get('cr')) / float(point.get('raw_cr'))
    if speed is None or gain is None:
        return None
    value = float(gain) * math.log1p(speed)
    return value if math.isfinite(value) else None


def measured_bytes(measurement):
    repeats = measurement.get('repeats') or []
    return sum(int(repeat.get('original') or 0) for repeat in repeats)


def measured_pages(measurement):
    return int(measurement.get('pages') or 0)


def point_key(point):
    return point.get('config'), point.get('codec')


def evaluate_table(table, dataset=None, route=None, weight=.5):
    measurements = table.get('measurements', [])
    verified_small = [
        item for item in measurements
        if item.get('scope') == 'small' and item.get('verify')
    ]
    verified_full = [
        item for item in measurements
        if item.get('scope') == 'full' and item.get('verify')
    ]
    failed = [item for item in measurements if not item.get('verify')]

    unique_full = {}
    for item in verified_full:
        unique_full[point_key(item)] = item
    unique_small = {}
    for item in verified_small:
        unique_small[point_key(item)] = item

    candidate_cells = 0
    for codecs in (table.get('table') or {}).values():
        for levels in codecs.values():
            if levels.get('small') is not None or levels.get('full') is not None:
                candidate_cells += 1

    scored = [
        dict(item, utility=utility(item, weight))
        for item in unique_full.values()
    ]
    scored = [item for item in scored if item['utility'] is not None]
    oracle = max(scored, key=lambda item: item['utility']) if scored else None
    selected = ((table.get('fronts') or {}).get('full') or {}).get('knee')
    selected_utility = utility(selected, weight) if selected else None
    regret = None
    if oracle and selected_utility is not None and oracle['utility'] > 0:
        regret = max(0.0, (oracle['utility'] - selected_utility) / oracle['utility'])

    total_tests = len(measurements)
    full_tests = len(verified_full)
    small_tests = len(verified_small)
    return {
        'schema': SCHEMA,
        'dataset': dataset,
        'route': route,
        'round_id': table.get('round_id'),
        'weight': weight,
        'candidate_space': candidate_cells,
        'small_verified_tests': small_tests,
        'full_verified_tests': full_tests,
        'failed_tests': len(failed),
        'small_coverage': small_tests / candidate_cells if candidate_cells else None,
        'full_coverage': full_tests / candidate_cells if candidate_cells else None,
        'total_measured_bytes': sum(measured_bytes(item) for item in measurements),
        'total_measured_pages': sum(measured_pages(item) for item in measurements),
        'total_elapsed_seconds': sum(
            float(item.get('elapsed_seconds') or 0) for item in measurements
        ),
        'probe_to_full_ratio': small_tests / full_tests if full_tests else None,
        'selection_available': selected is not None,
        'selected': selected,
        'selected_utility': selected_utility,
        'observed_oracle': oracle,
        'observed_oracle_utility': oracle['utility'] if oracle else None,
        'utility_regret': regret,
        'regret_reference': 'best verified full candidate observed in this round',
        'utility_definition': 'normalized compression ratio * log1p(weighted encode/decode rate)',
        'test_efficiency': (
            selected_utility / total_tests if selected_utility is not None and total_tests else None
        ),
    }


def evaluate_run(run_dir, weight=.5):
    tables = []
    for path in sorted(Path(run_dir).glob('*/*/table.json')):
        route = path.parent.parent.name
        dataset = path.parent.name
        table = json.loads(path.read_text(encoding='utf-8'))
        tables.append(evaluate_table(table, dataset, route, weight))
    if not tables:
        raise ValueError('No AutoSelection table.json files found')
    coverage = [row['full_coverage'] for row in tables if row['full_coverage'] is not None]
    regrets = [row['utility_regret'] for row in tables if row['utility_regret'] is not None]
    return {
        'schema': SCHEMA,
        'run_dir': str(Path(run_dir).resolve()),
        'weight': weight,
        'table_count': len(tables),
        'total_small_verified_tests': sum(row['small_verified_tests'] for row in tables),
        'total_full_verified_tests': sum(row['full_verified_tests'] for row in tables),
        'total_failed_tests': sum(row['failed_tests'] for row in tables),
        'total_measured_bytes': sum(row['total_measured_bytes'] for row in tables),
        'total_measured_pages': sum(row['total_measured_pages'] for row in tables),
        'total_elapsed_seconds': sum(row['total_elapsed_seconds'] for row in tables),
        'mean_full_coverage': sum(coverage) / len(coverage) if coverage else None,
        'mean_utility_regret': sum(regrets) / len(regrets) if regrets else None,
        'max_utility_regret': max(regrets) if regrets else None,
        'tables': tables,
    }
