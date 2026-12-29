import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))

from benchmark_catalog import Catalog


class BenchmarkCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = Catalog()

    def test_primary_catalog_has_all_released_datasets(self):
        rows = self.catalog.datasets(collection='primary-kv')
        self.assertEqual(len(rows), 6)
        self.assertEqual(
            {row['storage_dtype'] for row in rows},
            {'bf16', 'fp8_e4m3fn', 'fp8_e5m2'},
        )
        for row in rows:
            self.assertEqual(len(row['distribution']['sha256']), 64)
            self.assertGreater(row['block_bytes'], 0)

    def test_managed_dataset_path_uses_explicit_root(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.catalog.path('common_qwen_bf16', temp)
            self.assertEqual(path, Path(temp).resolve() / 'common_qwen_bf16.pt')

    def test_external_component_resolution_uses_variants(self):
        with tempfile.TemporaryDirectory() as temp:
            artifact = self.catalog.resolve_external(
                'm05-linear-state',
                'recurrent_state',
                'CHAT-01',
                'decode_end',
                1,
                temp,
            )
            metadata = self.catalog.resolve_external(
                'm05-linear-state',
                'state_1',
                'CHAT-01',
                'decode_end',
                1,
                temp,
                metadata=True,
            )
            self.assertEqual(
                artifact.relative_to(Path(temp).resolve()).as_posix(),
                'pt/CHAT-01/decode_end/rank_0001/state_1_recurrent.pt',
            )
            self.assertEqual(
                metadata.relative_to(Path(temp).resolve()).as_posix(),
                'evidence/aggregate_metadata/CHAT-01/decode_end/'
                'rank_0001/state_1_recurrent.json',
            )

    def test_external_resolution_rejects_unknown_variant(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(KeyError):
                self.catalog.resolve_external(
                    'm05-linear-state',
                    'short_conv_state',
                    'UNKNOWN',
                    'decode_end',
                    0,
                    temp,
                )

    def test_codec_cards_cover_profiles_and_routes(self):
        cards = {card['id']: card for card in self.catalog.codec_cards()}
        self.assertIn('nvcomp', cards)
        self.assertIn('splitzip', cards)
        self.assertIn('paper-5090', cards['splitzip']['recommended_profiles'])
        self.assertIn('GPU-GPU', cards['splitzip']['routes'])


if __name__ == '__main__':
    unittest.main()
