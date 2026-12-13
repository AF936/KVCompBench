"""Merged display snapshots preserve their source tables."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'benchmark'), str(ROOT / 'benchmark/compression_framework')]
spec = importlib.util.spec_from_file_location('merge_display', ROOT / 'scripts/merge_autoselection.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class MergeAutoselection(unittest.TestCase):
    def source(self, root, name, dataset):
        folder = root / name / 'run/CPU-CPU' / dataset
        folder.mkdir(parents=True)
        (folder / 'table.json').write_text(json.dumps({'measurements': []}))
        connection = sqlite3.connect(folder / 'progress.sqlite')
        connection.execute('create table results (value)')
        connection.execute('insert into results values (?)', (name,))
        connection.commit()
        connection.close()
        return root / name

    def test_combined_snapshot_preserves_sources_and_has_independent_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            a = self.source(root, 'bf16', 'model_bf16')
            b = self.source(root, 'fp8', 'model_fp8_e4m3fn')
            original = module.digest(a / 'run/CPU-CPU/model_bf16/progress.sqlite')
            result = module.merge([a, b], root / 'full')
            self.assertEqual(result['records'], 2)
            self.assertEqual(len(result['tables']), 2)
            self.assertEqual(module.digest(a / 'run/CPU-CPU/model_bf16/progress.sqlite'), original)
            (a / 'run/CPU-CPU/model_bf16/table.json').write_text('changed source')
            self.assertNotEqual((root / 'full/run/CPU-CPU/model_bf16/table.json').read_text(), 'changed source')

    def test_duplicate_tables_are_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            a = self.source(root, 'a', 'same')
            b = self.source(root, 'b', 'same')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                module.merge([a, b], root / 'full')
            self.assertFalse((root / 'full').exists())


if __name__ == '__main__':
    unittest.main()
