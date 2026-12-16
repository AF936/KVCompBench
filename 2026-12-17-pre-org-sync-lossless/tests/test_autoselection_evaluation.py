import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark' / 'autoselection'))

from evaluation import evaluate_table, utility


class AutoSelectionEvaluationTests(unittest.TestCase):
    def table(self):
        good = {
            'config': 'channel', 'codec': 'zstd:3', 'scope': 'full',
            'verify': True, 'normalized_cr': 1.20, 'cr': 1.32, 'raw_cr': 1.10,
            'enc': 100, 'dec': 200, 'pages': 4, 'elapsed_seconds': 2,
            'repeats': [{'original': 1000}],
        }
        best = {
            'config': 'bitplanes', 'codec': 'zstd:3', 'scope': 'full',
            'verify': True, 'normalized_cr': 1.30, 'cr': 1.43, 'raw_cr': 1.10,
            'enc': 90, 'dec': 180, 'pages': 4, 'elapsed_seconds': 3,
            'repeats': [{'original': 1000}],
        }
        small = dict(good, scope='small', pages=1, elapsed_seconds=.1)
        return {
            'round_id': 'round',
            'measurements': [good, best, small, {'verify': False, 'scope': 'full'}],
            'table': {
                'channel': {'zstd:3': {'small': small, 'full': good}},
                'bitplanes': {'zstd:3': {'small': small, 'full': best}},
                'prediction': {'lz4': {'small': None, 'full': None}},
            },
            'fronts': {'full': {'knee': good}},
        }

    def test_coverage_cost_and_regret(self):
        result = evaluate_table(self.table(), 'data', 'CPU-CPU', .5)
        self.assertEqual(result['candidate_space'], 2)
        self.assertEqual(result['full_verified_tests'], 2)
        self.assertEqual(result['small_verified_tests'], 1)
        self.assertEqual(result['small_coverage'], .5)
        self.assertEqual(result['failed_tests'], 1)
        self.assertEqual(result['full_coverage'], 1)
        self.assertEqual(result['total_measured_bytes'], 3000)
        self.assertEqual(result['total_measured_pages'], 9)
        self.assertGreater(result['utility_regret'], 0)
        self.assertEqual(
            result['observed_oracle']['config'],
            max(({'config': 'channel', 'enc': 100, 'dec': 200, 'normalized_cr': 1.2},
                 {'config': 'bitplanes', 'enc': 90, 'dec': 180, 'normalized_cr': 1.3}),
                key=lambda item: utility(item, .5))['config'],
        )

    def test_invalid_rate_has_no_utility(self):
        self.assertIsNone(utility({'enc': 0, 'dec': 1, 'normalized_cr': 1}, .5))

    def test_utility_derives_normalized_gain_from_ratio(self):
        self.assertIsNotNone(utility({'enc': 1, 'dec': 1, 'cr': 1.2, 'raw_cr': 1.0}, .5))


if __name__ == '__main__':
    unittest.main()
