import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark/compression_framework'))

from benchmark_results import normalize_result, split_results


class BenchmarkResultTests(unittest.TestCase):
    def row(self):
        return {
            'dataset': 'sample',
            'codec': 'zstd:3',
            'execution_path': 'CPU-CPU',
            'page_tokens': '128',
            'block_bytes': '131072',
            'timing_version': 'v1',
            'blocks': '4',
            'verified_blocks': '4',
            'validation_only': 'False',
            'raw_bytes': '1000',
            'compressed_bytes': '500',
            'compression_ratio': '',
            'encode_mib_s': '10',
            'decode_mib_s': '20',
            'encode_page_mib_s': '9',
            'decode_page_mib_s': '19',
        }

    def test_domains_are_separated(self):
        result = split_results([self.row()])
        record = result['records'][0]
        self.assertEqual(record['schema'], 'kvcompbench.result.v1')
        self.assertTrue(record['correctness']['full_input'])
        self.assertEqual(record['storage']['compression_ratio'], 2)
        self.assertEqual(record['storage']['storage_saved_fraction'], .5)
        self.assertEqual(record['serving']['decode_mib_s'], 20)
        self.assertNotIn('encode_mib_s', result['storage'][0])
        self.assertNotIn('compressed_bytes', result['serving'][0])

    def test_incomplete_correctness_is_not_full_input(self):
        row = self.row()
        row['verified_blocks'] = '3'
        record = normalize_result(row)
        self.assertEqual(record['correctness']['status'], 'incomplete')
        self.assertFalse(record['correctness']['full_input'])

    def test_validation_only_is_not_full_input(self):
        row = self.row()
        row['validation_only'] = 'True'
        record = normalize_result(row)
        self.assertTrue(record['correctness']['validation_only'])
        self.assertFalse(record['correctness']['full_input'])

    def test_missing_block_counts_are_not_a_pass(self):
        row = self.row()
        row['blocks'] = ''
        row['verified_blocks'] = ''
        record = normalize_result(row)
        self.assertEqual(record['correctness']['status'], 'incomplete')
        self.assertFalse(record['correctness']['full_input'])


if __name__ == '__main__':
    unittest.main()
