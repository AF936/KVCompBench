"""Release audits reject omitted adapters and bundled upstream implementation trees."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('source_release_check', ROOT / 'scripts/check_source_release.py')
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class SourceRelease(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.folder = self.root / 'benchmark/compressors/demo'
        self.folder.mkdir(parents=True)
        (self.folder / 'api.py').write_bytes(b'demo adapter\n')
        self.tracked = ['benchmark/compressors/demo/' + n for n in ('api.py', 'codec.json', 'install.json')]
        self.manifest = dict(revision='pinned', build_inputs={'api.py': hashlib.sha256(b'demo adapter\n').hexdigest()})

    def check(self):
        packages = {'demo': dict(folder=self.folder, manifest=self.manifest,
                                entries=[dict(name='demo', file='api.py')])}
        with patch.object(release, 'inventory', return_value=packages), patch.object(
                release.subprocess, 'check_output', return_value=('\0'.join(self.tracked) + '\0').encode()):
            return release.check(self.root)

    def test_direct_source_download_is_checksum_pinned(self):
        self.manifest['sources'] = {'files': {'upstream.c': {
            'url': 'https://example.invalid/fixed/upstream.c', 'sha256': 'a' * 64}}}
        self.assertEqual(self.check()['status'], 'passed')

    def test_missing_adapter_is_rejected(self):
        self.tracked.remove('benchmark/compressors/demo/api.py')
        with self.assertRaisesRegex(ValueError, 'Unpublished adapter'):
            self.check()

    def test_changed_build_input_is_rejected(self):
        (self.folder / 'api.py').write_bytes(b'changed adapter\n')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            self.check()

    def test_vendored_upstream_is_rejected(self):
        self.tracked.append('benchmark/compressors/demo/upstream/implementation.c')
        with self.assertRaisesRegex(ValueError, 'third-party source tree'):
            self.check()

    def test_published_codec_without_plugin_is_rejected(self):
        path = self.root / 'benchmark/output/raw/full/result.csv'
        path.parent.mkdir(parents=True)
        path.write_text('codec\nomitted-codec\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Published codecs missing'):
            self.check()


if __name__ == '__main__':
    unittest.main()
