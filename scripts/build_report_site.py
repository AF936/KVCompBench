"""Publish only the current AutoSelection and native benchmark HTML reports."""
import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def build(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Site output must be empty: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    navigation = ('<nav style="padding:12px 24px;background:#fff;border-bottom:1px solid #dce5ee;'
                  'font:15px system-ui;display:flex;gap:24px;flex-wrap:wrap">'
                  '<a href="index.html">AutoSelection</a>'
                  '<a href="heatmap.html">原生 Benchmark</a></nav>')
    for source, name in [
        (ROOT / 'benchmark/output/auto/bf16/report/index.html', 'index.html'),
        (ROOT / 'benchmark/output/raw/full/heatmap.html', 'heatmap.html'),
    ]:
        report = source.read_text(encoding='utf-8')
        if re.search(r'<body\b[^>]*>', report, flags=re.I):
            report = re.sub(r'(<body\b[^>]*>)', lambda m: m.group(1) + navigation,
                            report, count=1, flags=re.I)
        else:
            report = report.replace('</style>', '</style>' + navigation, 1)
        (output / name).write_text(report, encoding='utf-8')
    (output / '.nojekyll').touch()
    print('Built two report pages:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '_site')
    build(parser.parse_args().output)
