"""Write a machine-readable AutoSelection quality-and-cost summary."""
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark' / 'autoselection'))

from evaluation import evaluate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--encode-weight', type=float, default=.5)
    args = parser.parse_args()
    if not 0 <= args.encode_weight <= 1:
        parser.error('--encode-weight must be between 0 and 1')
    if args.output.exists():
        parser.error('output already exists')
    result = evaluate_run(args.run_dir, args.encode_weight)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    print(
        json.dumps(
            {
                'output': str(args.output),
                'tables': result['table_count'],
                'small_tests': result['total_small_verified_tests'],
                'full_tests': result['total_full_verified_tests'],
                'mean_full_coverage': result['mean_full_coverage'],
                'mean_utility_regret': result['mean_utility_regret'],
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
