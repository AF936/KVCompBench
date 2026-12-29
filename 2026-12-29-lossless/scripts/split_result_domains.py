"""Split a benchmark result CSV into correctness, storage and serving views."""
import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark/compression_framework'))

from benchmark_results import read_results, split_results


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8', newline='\n')
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        parser.error('output directory must be absent or empty')
    result = split_results(read_results(args.input))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'correctness.csv', result['correctness'])
    write_csv(output / 'storage.csv', result['storage'])
    write_csv(output / 'serving.csv', result['serving'])
    (output / 'records.json').write_text(
        json.dumps(result['records'], indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    (output / 'summary.json').write_text(
        json.dumps(
            {
                'schema': 'kvcompbench.result-domains.v1',
                'source': str(args.input),
                'records': len(result['records']),
                'domains': {
                    'correctness': len(result['correctness']),
                    'storage': len(result['storage']),
                    'serving': len(result['serving']),
                },
            },
            indent=2,
        )
        + '\n',
        encoding='utf-8',
        newline='\n',
    )
    print(output)


if __name__ == '__main__':
    main()
