"""AutoSelection must use measured page geometry rather than pre-alignment settings."""
import csv,hashlib,importlib.util,json,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('baseline_geometry',ROOT/'benchmark/autoselection/baseline_config.py')
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
class Geometry(unittest.TestCase):
 def test_raw_alignment_overrides_settings(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'sample.pt').write_bytes(b'input')
   (p/'settings-run.ini').write_text('[benchmark_datasets]\nsample.pt=128\n[dataset:sample.pt]\nlayout=kv\npage_tokens=128\n')
   row=dict(dataset='sample',validation_only='False',verified_blocks='3',blocks='3',job_fingerprint='job',timing_version='v1',cpu_encode_threads='1',page_tokens='96',block_bytes='90816')
   with (p/'result.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
   (p/'job_job.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(b'input').hexdigest(),timing='v1')))
   layout=baseline.load_manifest(p,p,'sample')['sample.pt']['layout']
   self.assertEqual(layout['page_tokens'],96);self.assertEqual(layout['block_bytes'],90816)
if __name__=='__main__':unittest.main()
