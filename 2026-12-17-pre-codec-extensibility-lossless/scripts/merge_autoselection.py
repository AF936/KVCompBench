"""Create an independent display snapshot from completed AutoSelection runs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import uuid

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def merge(sources, output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Display snapshot already exists: ' + str(output))
    plan = []
    seen = set()
    for source in map(lambda p: Path(p).resolve(), sources):
        run = source / 'run'
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Source and display paths overlap')
        rounds = source / 'rounds.json'
        if rounds.exists():
            state = json.loads(rounds.read_text(encoding='utf-8'))
            if state['rounds'][state['active']]['status'] != 'complete':
                raise ValueError('Source round is not complete: ' + str(source))
        tables = sorted(run.glob('*/*/table.json'))
        if not tables:
            raise ValueError('No lookup tables found: ' + str(source))
        for table in tables:
            key = table.parent.relative_to(run)
            if key.as_posix() in seen:
                raise ValueError('Duplicate model/path table: ' + key.as_posix())
            seen.add(key.as_posix())
            files = [p for p in sorted(table.parent.iterdir())
                     if p.is_file() and p.suffix in ('.json', '.sqlite')]
            if not (table.parent / 'progress.sqlite').is_file():
                raise ValueError('Missing measurement database: ' + str(table.parent))
            for p in files:
                if p.is_symlink() or not p.resolve().is_relative_to(source):
                    raise ValueError('Snapshot path escapes source: ' + str(p))
            plan.append((source, key, files))
    output.parent.mkdir(parents=True, exist_ok=True)
    size = sum(p.stat().st_size for _, _, files in plan for p in files)
    if shutil.disk_usage(output.parent).free < size + 100 * 1024 * 1024:
        raise OSError('Insufficient space for an independent display snapshot')
    staging = output.parent / ('.' + output.name + '-building-' + uuid.uuid4().hex)
    staging.mkdir()
    manifest = dict(kind='display-snapshot', sources=[str(Path(p).resolve()) for p in sources],
                    tables=[], sha256={}, records=0)
    for source, key, files in plan:
        target = staging / 'run' / key
        target.mkdir(parents=True)
        for p in files:
            expected = digest(p)
            copied = target / p.name
            shutil.copyfile(p, copied)
            if digest(copied) != expected or digest(p) != expected:
                raise ValueError('Source changed during snapshot: ' + str(p))
            manifest['sha256'][copied.relative_to(staging).as_posix()] = expected
        database = sqlite3.connect((target / 'progress.sqlite').as_uri() + '?mode=ro', uri=True)
        try:
            if database.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('Invalid snapshot database: ' + str(key))
            count = database.execute('SELECT COUNT(*) FROM results').fetchone()[0]
        finally:
            database.close()
        manifest['records'] += count
        manifest['tables'].append(dict(table=key.as_posix(), source=str(source), records=count))
    (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    (staging / 'README.md').write_text('# Combined AutoSelection display snapshot\n\nIndependent copies of completed source tables. Original BF16/FP8 results are retained. Model, precision, route, and round provenance remain separate. This directory is for report generation, not for starting a new measurement round.\n', encoding='utf-8')
    staging.rename(output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', nargs='+', type=Path, default=[ROOT / 'benchmark/output/auto/bf16', ROOT / 'benchmark/output/auto/fp8'])
    parser.add_argument('--output', type=Path, default=ROOT / 'benchmark/output/auto/full')
    args = parser.parse_args()
    result = merge(args.sources, args.output)
    print(json.dumps(dict(output=str(args.output), tables=len(result['tables']), records=result['records'])))
