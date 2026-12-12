"""Collection provenance, stable identities, and standalone report snapshots."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'benchmark/compression_framework'),str(ROOT/'benchmark/autoselection'),str(ROOT/'tests')]
from input_collection import collection_snapshot, dataset_id, dataset_filename
from test_raw_only import raw_baseline
import report

class Collections(unittest.TestCase):
    def test_distinct_same_names_and_roundtrip(self):
        self.assertNotEqual(dataset_id('a/cache.pt'),dataset_id('b/cache.pt'))
        for filename in ['a/cache.pt','a%2F/cache.pt','中文/cache.pt','cache.pt']:
            self.assertEqual(dataset_filename(dataset_id(filename)),filename)
        for filename in ['../cache.pt','C:/cache.pt','/cache.pt']:
            with self.assertRaises(ValueError):collection_snapshot('.',filename)

    def test_report_keeps_readme_when_input_is_gone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'input/capture';folder.mkdir(parents=True)
            text='# Capture\nModel: original model\n<script>alert(1)</script>'
            (folder/'README.md').write_bytes(text.encode('utf-8'))
            snapshot=collection_snapshot(root/'input','capture/cache.pt')
            self.assertEqual(snapshot['name'],'capture')
            baseline=raw_baseline(root)
            job=baseline/'job_deadbeef.json'
            job.write_text(json.dumps(dict(input_sha256='ab'*32,dataset='capture/cache.pt',dataset_metadata={'input_collection':snapshot})),encoding='utf-8')
            (folder/'README.md').unlink()
            report.render(baseline,None,root/'out',raw_only=True)
            artifact=json.loads((root/'out/results.json').read_text(encoding='utf-8'))
            self.assertEqual(artifact['datasets'][0]['input_collection']['readme']['text'],text)
            html=(root/'out/index.html').read_text(encoding='utf-8')
            self.assertNotIn('<script>alert(1)</script>',html)
            self.assertIn('readme.textContent=',html)

if __name__=='__main__':unittest.main()
