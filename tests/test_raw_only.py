"""Raw-only mode: native benchmark rendered by the AutoSelection report."""
import configparser
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'benchmark/autoselection'),
                str(ROOT / 'benchmark/compression_framework')]
import report


def raw_baseline(root):
    folder = root / 'raw'
    folder.mkdir(parents=True)
    (folder / 'settings-run.ini').write_text(
        '[benchmark_datasets]\ncommon_qwen_bf16.pt = 131072\n'
        '[dataset:common_qwen_bf16.pt]\nlayout = kv\ndtype = bf16\npage_tokens = 32\n'
        'axes = layer,kv,batch,head,token,dim\nkv_semantics = separate\n', encoding='utf-8')
    (folder / 'job_deadbeef.json').write_text(json.dumps({'input_sha256': 'ab' * 32}), encoding='utf-8')
    (folder / 'result.csv').write_text(
        'dataset,execution_path,codec,validation_only,blocks,verified_blocks,'
        'compression_ratio,encode_mib_s,decode_mib_s,job_fingerprint,block_bytes,page_tokens,'
        'storage_dtype,layout,page_format,quantization_origin,raw_bytes\n'
        'common_qwen_bf16,CPU-CPU,gzip,False,10,10,2.5,100,200,deadbeef,131072,32,bf16,kv,'
        'tensor-bytes-v1,unspecified,1310720\n'
        'common_qwen_bf16,CPU-GPU,zstd:3,False,10,10,2.8,80,300,deadbeef,131072,32,bf16,kv,'
        'tensor-bytes-v1,unspecified,1310720\n',
        encoding='utf-8')
    return folder


def payload(text):
    start = text.index('const report=') + len('const report=')
    end = text.index(';\nconst RAW_ONLY', start)
    return json.loads(text[start:end])


class RawOnlyReport(unittest.TestCase):
    def test_render_without_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = raw_baseline(root)
            page = report.render(baseline, None, root / 'out', .5, True)
            text = page.read_text(encoding='utf-8')
            self.assertEqual(page.name, 'index.html')
            self.assertIn('"raw_only": true', text)
            self.assertIn('"configs": []', text)
            self.assertIn('"config": "native"', text)
            self.assertIn('"codec": "gzip"', text)
            self.assertNotIn('<a class="report-link" href="heatmap.html"', text)
            self.assertNotIn('打开完整 Benchmark 热力图', text)
            self.assertIn("el('prep-section').hidden=true", text)
            self.assertIn('输入数据', text)
            self.assertIn("id=\"dataset-table\"", text)

    def test_dataset_catalog_describes_the_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = raw_baseline(root)
            page = report.render(baseline, None, root / 'out', .5, True)
            data = payload(page.read_text(encoding='utf-8'))
            self.assertEqual([item['id'] for item in data['datasets']], ['common_qwen_bf16'])
            item = data['datasets'][0]
            self.assertEqual(item['model'], '')
            self.assertEqual(item['dtype_label'], 'BF16')
            self.assertEqual(item['pages'], 10)
            self.assertEqual(item['page_tokens'], '32')
            self.assertEqual(item['block_bytes'], 131072)
            self.assertEqual(item['bytes'], 1310720)
            self.assertEqual(item['layout'], 'kv')
            self.assertEqual(item['kv_semantics'], 'separate')
            self.assertEqual(item['page_format'], 'tensor-bytes-v1')
            self.assertEqual(item['quantization_origin'], 'unspecified')
            self.assertEqual(item['routes'], ['CPU-CPU', 'CPU-GPU'])
            self.assertEqual(item['sha256'], 'ab' * 32)

    def test_adaptive_render_keeps_preprocessing_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = raw_baseline(root)
            page = report.render(baseline, None, root / 'out', .5, False)
            text = page.read_text(encoding='utf-8')
            self.assertIn('"raw_only": false', text)
            self.assertNotIn('"configs": []', text)
            self.assertEqual(len(payload(text)['datasets']), 1)


