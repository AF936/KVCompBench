"""Generate the current report templates from output data and build a two-page site."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build(output, sync_docs=False):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Site output must be empty: ' + str(output))
    raw = ROOT / 'benchmark/output/raw/full'
    auto = ROOT / 'benchmark/output/auto/bf16'
    subprocess.run([sys.executable, str(ROOT / 'benchmark/autoselection/report.py'),
                    '--baseline', str(raw), '--run-dir', str(auto / 'run'),
                    '--out', str(auto / 'report')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'benchmark/html_report.py'), str(raw)],
                   cwd=ROOT, check=True)
    output.mkdir(parents=True, exist_ok=True)
    for source, name in [(auto / 'report/index.html', 'index.html'),
                         (raw / 'heatmap.html', 'heatmap.html')]:
        # Keep generated output and published pages byte-identical across platforms.
        canonical = source.read_bytes().replace(b"\r\n", b"\n")
        source.write_bytes(canonical)
        shutil.copyfile(source, output / name)
        if sync_docs:
            (ROOT / 'docs').mkdir(exist_ok=True)
            shutil.copyfile(source, ROOT / 'docs' / name)
    (output / '.nojekyll').touch()
    manifest = ROOT / 'benchmark/output/publication-manifest.json'
    if manifest.exists():
        record = json.loads(manifest.read_text(encoding='utf-8'))
        for relative in record.get('sha256', {}):
            path = manifest.parent / relative
            if path.is_file():
                record['sha256'][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('Built two pages from output data using current templates:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '_site')
    parser.add_argument('--sync-docs', action='store_true',
                        help='Update the two generated docs pages for legacy organization Pages')
    args = parser.parse_args()
    build(args.output, args.sync_docs)
