"""Normalize raw benchmark rows into correctness, storage and serving domains."""
import csv
from pathlib import Path


SCHEMA = 'kvcompbench.result.v1'


def number(value, cast=float):
    if value in (None, ''):
        return None
    return cast(value)


def boolean(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == 'true'


def normalize_result(row):
    raw = number(row.get('raw_bytes'), int)
    compressed = number(row.get('compressed_bytes'), int)
    ratio = number(row.get('compression_ratio'))
    if ratio is None and raw is not None and compressed:
        ratio = raw / compressed
    blocks = number(row.get('blocks'), int)
    verified = number(row.get('verified_blocks'), int)
    complete = (
        blocks is not None
        and verified is not None
        and blocks == verified
        and not boolean(row.get('validation_only', False))
    )
    return {
        'schema': SCHEMA,
        'identity': {
            'dataset': row.get('dataset'),
            'codec': row.get('codec'),
            'execution_path': row.get('execution_path'),
            'page_tokens': number(row.get('page_tokens'), int),
            'block_bytes': number(row.get('block_bytes'), int),
            'timing_version': row.get('timing_version'),
        },
        'correctness': {
            'status': (
                'pass'
                if blocks is not None and verified is not None and blocks == verified
                else 'incomplete'
            ),
            'blocks': blocks,
            'verified_blocks': verified,
            'validation_only': boolean(row.get('validation_only', False)),
            'full_input': complete,
        },
        'storage': {
            'raw_bytes': raw,
            'compressed_bytes': compressed,
            'compression_ratio': ratio,
            'storage_saved_fraction': 1 - 1 / ratio if ratio and ratio > 0 else None,
        },
        'serving': {
            'encode_mib_s': number(row.get('encode_mib_s')),
            'decode_mib_s': number(row.get('decode_mib_s')),
            'encode_page_mib_s': number(row.get('encode_page_mib_s')),
            'decode_page_mib_s': number(row.get('decode_page_mib_s')),
        },
    }


def split_results(rows):
    records = [normalize_result(row) for row in rows]
    correctness = []
    storage = []
    serving = []
    for record in records:
        correctness.append(dict(record['identity'], **record['correctness']))
        storage.append(dict(record['identity'], **record['storage']))
        serving.append(dict(record['identity'], **record['serving']))
    return {
        'records': records,
        'correctness': correctness,
        'storage': storage,
        'serving': serving,
    }


def read_results(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))
