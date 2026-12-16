"""Selected local results can be merged without losing their source identity."""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LocalResultsMerge(unittest.TestCase):
    def test_selected_uploads_are_namespaced_into_one_report(self):
        node = shutil.which('node')
        if not node:
            self.skipTest('Node.js is required to execute the browser merge helper')
        script = r"""
const assert = require('assert');
const { mergeLocalReports } = require('./viewer/import.js');
function item(source, config, mode = 'preprocessing') {
  return {
    source,
    report: {
      schema: 'kvcompbench.results.v1',
      mode,
      encode_weight: 0.5,
      groups: [{
        dataset: 'same', route: 'CPU-CPU',
        points: [{codec: 'gzip', config, scope: 'small', cr: 1, enc: 1, dec: 1, tp: 1}],
        base: ['gzip'], failures: [], omissions: {},
      }],
      configs: ['native', config],
      datasets: [{id: 'same', routes: ['CPU-CPU'], comparison_source: null}],
      details: {},
      raw_only: mode === 'raw',
      native_records: [{dataset: 'same', codec: 'gzip'}],
      tables: [{dataset: 'same', route: 'CPU-CPU'}],
      native_omissions: {},
      capabilities: [{dataset: 'same', codec: 'gzip'}],
    },
  };
}
const all = [
  item('results.json', 'bitplanes'),
  item('results.json', 'delta'),
  item('ignored.json', 'zstd'),
];
const merged = mergeLocalReports([all[0], all[1]]);
assert.strictEqual(merged.datasets.length, 2);
assert.strictEqual(new Set(merged.datasets.map(d => d.id)).size, 2);
assert.deepStrictEqual(merged.datasets.map(d => d.comparison_source), [
  'results.json #1', 'results.json #2',
]);
assert.ok(!merged.sources.some(source => source.label === 'ignored.json'));
assert.deepStrictEqual(merged.groups.map(g => g.dataset), merged.datasets.map(d => d.id));
assert.deepStrictEqual(merged.configs, ['native', 'bitplanes', 'delta']);
assert.ok(merged.native_records.every(r => r.dataset.startsWith('results.json #')));
assert.strictEqual(merged.mode, 'preprocessing');
assert.strictEqual(merged.raw_only, false);
const raw = mergeLocalReports([
  item('raw-a.json', 'native', 'raw'),
  item('raw-b.json', 'native', 'raw'),
]);
assert.strictEqual(raw.mode, 'raw');
assert.strictEqual(raw.raw_only, true);
"""
        result = subprocess.run(
            [node, '-e', script],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
