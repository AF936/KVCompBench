import configparser
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))

from benchmark_profiles import apply_profile, get_profile, load_profiles
from benchmark_catalog import Catalog


class BenchmarkProfileTests(unittest.TestCase):
    def test_profiles_have_distinct_purposes(self):
        profiles = load_profiles()
        self.assertEqual(
            set(profiles),
            {'smoke', 'core-cpu', 'gpu-cu13', 'paper-5090', 'full-cache'},
        )
        self.assertIn('correctness', profiles['smoke']['result_domains'])
        self.assertEqual(profiles['gpu-cu13']['routes'], ['CPU-GPU', 'GPU-GPU'])
        self.assertEqual(profiles['smoke']['collections'], ['primary-kv'])
        self.assertIn('recurrent_state', profiles['full-cache']['components'])

    def test_apply_profile_merges_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'settings.txt'
            profile = apply_profile('smoke', output)
            self.assertEqual(profile['id'], 'smoke')
            config = configparser.ConfigParser(interpolation=None)
            config.read(output, encoding='utf-8')
            self.assertEqual(
                config['benchmark']['codecs'],
                'identity,gzip,zlib,bz2,lzma',
            )
            self.assertEqual(config['benchmark']['codec_set'], 'core')
            self.assertEqual(config['scheduler']['enabled'], 'false')

    def test_apply_profile_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'settings.txt'
            output.write_text('existing', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                apply_profile('smoke', output)

    def test_unknown_profile_is_rejected(self):
        with self.assertRaises(KeyError):
            get_profile('missing-profile')

    def test_profile_catalog_references_are_valid(self):
        catalog = Catalog()
        collections = {item['id'] for item in catalog.collections()}
        components = {
            item['component'] for item in catalog.datasets()
        }
        for external in catalog.external_collections():
            components.update(item['id'] for item in external['components'])
        for profile in load_profiles().values():
            self.assertLessEqual(set(profile['collections']), collections)
            self.assertLessEqual(set(profile['components']), components)


if __name__ == '__main__':
    unittest.main()
