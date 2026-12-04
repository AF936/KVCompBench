"""Publish the single-page AutoSelection report."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Site output must be empty: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    report = (ROOT / 'benchmark/output/auto/bf16/report/index.html').read_text(encoding='utf-8')
    (output / 'index.html').write_text(report, encoding='utf-8')
    (output / '.nojekyll').touch()
    print('Built report page:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '_site')
    build(parser.parse_args().output)
