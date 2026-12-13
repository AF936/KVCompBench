"""The published site comes from output, and old AST identities remain strict."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark/autoselection'))
import cell_identity
spec = importlib.util.spec_from_file_location('report_site', ROOT / 'scripts/build_report_site.py')
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


class WebsiteSource(unittest.TestCase):
    def test_build_does_not_require_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'site'
            site.build(out)
            self.assertTrue((out/'index.html').is_file())
            self.assertTrue((out/'import.js').is_file())
            self.assertIn('__REPORT_DATA__',(out/'template.html').read_text(encoding='utf-8'))
            self.assertFalse((out/'raw').exists())
            self.assertTrue((out/'blog/fp8-lossless-2026/index.html').is_file())

    def test_nonempty_destination_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); sentinel=out/'existing';sentinel.write_text('keep')
            with self.assertRaises(ValueError):site.build(out)
            self.assertEqual(sentinel.read_text(),'keep')

    def test_preprocessing_heatmap_is_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'site'
            site.build(out)
            template=(out/'template.html').read_text(encoding='utf-8')
            self.assertIn('id="prep-heat"',template)
            self.assertIn('function renderPrepHeat()',template)
            self.assertIn("renderTable('prep-heat'",template)
            self.assertIn("'gain',true,'Configuration',true",template)
            self.assertIn("renderTable('preprocessing-table',report.configs,columns,(row,codec)=>lookup(row,codec,'small'),metric,gain,'Configuration',true)",template)
            self.assertIn("gain?(p.gain-1)*100:p[metric]",template)
            self.assertIn('const GAIN_COLORS=',template)
            self.assertNotIn('id="lookup-details"',template)
            self.assertNotIn("renderTable('lookup'",template)

    def test_published_results_can_be_added_to_selective_local_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'site'
            site.build(out)
            index=(out/'index.html').read_text(encoding='utf-8')
            script=(out/'import.js').read_text(encoding='utf-8')
            template=(out/'template.html').read_text(encoding='utf-8')
            self.assertIn('id="show-to-local"',index)
            self.assertIn('Use in Local results',index)
            self.assertIn('id="local-merge-list"',index)
            self.assertIn('id="open-merge"',index)
            self.assertIn('<div id="merge-picker" class="merge-picker">',index)
            self.assertIn('copies only the selected results.json',index)
            self.assertIn('1 selected report will open as-is',script)
            self.assertIn('function mergeLocalReports(',script)
            self.assertIn('async function usePublishedAsLocal()',script)
            self.assertIn('function defaultPublishedIndex(',script)
            self.assertIn("entry?.mode==='preprocessing'",script)
            self.assertIn('select.value=String(defaultIndex)',script)
            self.assertIn('comparison_source',template)

    def test_old_ast_identity_accepts_same_code_but_rejects_modified_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            code = root / 'code'
            code.mkdir()
            implementation = code / 'autoselect.py'
            implementation.write_text('def transform(raw):\n    return raw\n', encoding='utf-8')
            saved = cell_identity.method_contract(code, 'bitplanes', legacy_ast=True)
            table = root / 'run/CPU-CPU/dataset'
            table.mkdir(parents=True)
            (table / 'table.json').write_text(json.dumps({'measurements': [dict(config='bitplanes', codec='gzip', scope='small', verify=True)]}))
            database = sqlite3.connect(table / 'progress.sqlite')
            database.execute('CREATE TABLE cell_identity (dataset, config, codec, scope, value)')
            database.execute('INSERT INTO cell_identity VALUES (?,?,?,?,?)', ('dataset','bitplanes','gzip','small',json.dumps(dict(baseline={},preprocessing=saved))))
            database.commit()
            database.close()
            baseline = root / 'raw'
            baseline.mkdir()
            (baseline / 'result.csv').write_text('dataset,execution_path,codec\ndataset,CPU-CPU,gzip\n')
            original = cell_identity.method_contract
            with patch.object(cell_identity, 'baseline_contract', return_value={}), patch.object(
                    cell_identity, 'method_contract', side_effect=lambda folder, config, **kw: original(code, config, **kw)):
                cell_identity.check_report(root / 'run', baseline)
                implementation.write_text('def transform(raw):\n    return raw[::-1]\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Preprocessing changed'):
                    cell_identity.check_report(root / 'run', baseline)
