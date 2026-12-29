"""Audit tracked source, pinned codec recipes and published codec coverage."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark/compression_framework'))
from codec_manager import inventory


def check(root=ROOT):
    root = Path(root).resolve()
    tracked = set(subprocess.check_output(
        ['git', '-C', str(root), 'ls-files', '-z']).decode().split('\0')) - {''}
    errors = []
    private = {'.venvs', '.runtime', '.triton_cache', '__pycache__',
               '.repository_archive', '.updates', 'run-cache'}
    compiled = {'.so', '.dll', '.dylib', '.o', '.a', '.class', '.jar', '.pyc'}
    for name in sorted(tracked):
        parts = Path(name).parts
        if any(part in private for part in parts):
            errors.append('Tracked runtime/cache path: ' + name)
        if name.startswith('benchmark/compressors/'):
            if any(part in {'upstream', 'dependencies', 'tmp'} for part in parts[3:]):
                errors.append('Tracked third-party source tree: ' + name)
            if Path(name).suffix in compiled:
                errors.append('Tracked compiled codec artifact: ' + name)
    packages = inventory(root / 'benchmark/compressors')
    codecs = set()
    for name, info in packages.items():
        codecs.update(entry['name'] for entry in info['entries'])
        folder = info['folder']
        manifest = info['manifest']
        for entry in ('codec.json', 'install.json'):
            if (folder / entry).relative_to(root).as_posix() not in tracked:
                errors.append('Unpublished package metadata: ' + name + '/' + entry)
        for relative, expected in manifest.get('build_inputs', {}).items():
            path = folder / relative
            if not path.resolve().is_relative_to(folder.resolve()):
                errors.append('Build input escapes package: ' + name + '/' + relative)
            elif path.relative_to(root).as_posix() not in tracked or not path.is_file():
                errors.append('Unpublished build input: ' + name + '/' + relative)
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                errors.append('Build-input checksum mismatch: ' + name + '/' + relative)
        sources = manifest.get('sources', {})
        for archive in sources.get('archives', {}).values():
            if not archive['url'].startswith('https://') or not re.fullmatch(r'[0-9a-f]{64}', archive.get('sha256', '')):
                errors.append('Unpinned source archive: ' + name)
        for relative, entry in sources.get('files', {}).items():
            location_valid = (entry.get('url', '').startswith('https://') if 'url' in entry
                              else entry.get('archive') in sources.get('archives', {}))
            if not location_valid or not re.fullmatch(r'[0-9a-f]{64}', entry.get('sha256', '')):
                errors.append('Unpinned source member: ' + name + '/' + relative)
        for spec in info['entries']:
            # Plugin metadata owns the actual adapter selection; do not import GPU APIs.
            for key in ('file',):
                if spec.get(key) and (folder / spec[key]).relative_to(root).as_posix() not in tracked:
                    errors.append('Unpublished adapter: ' + name + '/' + spec[key])
    raw = root / 'benchmark/output/raw/full/result.csv'
    published_rows = 0
    if raw.is_file():
        with raw.open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        published_rows = len(rows)
        missing = {row['codec'] for row in rows} - codecs
        if missing:
            errors.append('Published codecs missing from inventory: ' + ', '.join(sorted(missing)))
    if errors:
        raise ValueError('\n'.join(errors))
    return dict(packages=len(packages), codecs=len(codecs), raw_rows=published_rows,
                status='passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    print(json.dumps(check(parser.parse_args().root), indent=2))
