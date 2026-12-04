"""Build current benchmark reports and the maintained research blog."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def copy_blog(output):
    source = ROOT / 'blog'
    if not source.is_dir():
        return
    target = output / 'blog'
    shutil.copytree(source, target)
    # Article source links work in the checkout; published reports live at the site root.
    for page in target.rglob('*.html'):
        text = page.read_text(encoding='utf-8')
        text = text.replace('../../benchmark/output/index.html', '../../index.html')
        text = text.replace('../../benchmark/output/heatmap.html', '../../heatmap.html')
        page.write_text(text, encoding='utf-8', newline='\n')


def build(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Site output must be empty: ' + str(output))
    reports = ROOT / 'benchmark/output'
    raw = reports / 'raw/full'
    auto = ROOT / 'benchmark/output/auto/full'
    if not (auto / 'run').is_dir():
        auto = ROOT / 'benchmark/output/auto/bf16'
    subprocess.run([sys.executable, str(ROOT / 'benchmark/autoselection/report.py'),
                    '--baseline', str(raw), '--run-dir', str(auto / 'run'),
                    '--out', str(reports)], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'benchmark/html_report.py'), str(raw), '--out', str(reports)],
                   cwd=ROOT, check=True)
    output.mkdir(parents=True, exist_ok=True)
    for source, name in [(reports / 'index.html', 'index.html'),
                         (reports / 'heatmap.html', 'heatmap.html')]:
        # Keep generated output and published pages byte-identical across platforms.
        canonical = source.read_bytes().replace(b"\r\n", b"\n")
        source.write_bytes(canonical)
        shutil.copyfile(source, output / name)
    copy_blog(output)
    (output / '.nojekyll').touch()
    manifest = ROOT / 'benchmark/output/publication-manifest.json'
    if manifest.exists():
        record = json.loads(manifest.read_text(encoding='utf-8'))
        for relative in record.get('sha256', {}):
            path = manifest.parent / relative
            if path.is_file():
                record['sha256'][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name in ('index.html', 'heatmap.html'):
            record.setdefault('sha256', {})[name] = hashlib.sha256((reports / name).read_bytes()).hexdigest()
        manifest.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('Built current reports and research blog:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '_site')
    args = parser.parse_args()
    build(args.output)
