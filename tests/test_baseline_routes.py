"""Keep raw and preprocessing routes identical without weakening source checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'benchmark/compression_framework'),str(ROOT/'benchmark/autoselection')]
from baseline_config import baseline_route
from benchmark_routes import discover_routes
from measurement_identity import stage_sources
from adapters.benchmark_cpu import CPUBackend

class BaselineRoutes(unittest.TestCase):
    def resolve(self, raw):
        row=dict(codec='gzip',storage_dtype='bf16',execution_path='CPU-CPU',frame_format=raw.backend_id)
        with tempfile.TemporaryDirectory() as tmp:
            return baseline_route(ROOT, Path(tmp), row, dict(options=raw.options))

    def test_cpu_gzip_matches_raw_sources_and_roundtrips(self):
        raw=discover_routes(ROOT/'benchmark/compressors',execution_device='cpu')['gzip']
        route=self.resolve(raw)
        self.assertIsNone(route.gpu)
        self.assertEqual(route.options,raw.options)
        for stage in ('encode','decode'):
            self.assertEqual(stage_sources(ROOT,route,stage),stage_sources(ROOT,raw,stage))
        runtime=CPUBackend(route);payload=b'raw gzip provenance '*64;runtime.setup(payload)
        frame=runtime.finish_encode(runtime.encode(payload),len(payload))
        self.assertEqual(runtime.cpu_decoder()(frame,len(payload)),payload)

    def test_declared_frame_variant_is_preserved(self):
        raw=discover_routes(ROOT/'benchmark/compressors',execution_device='declared')['gzip']
        route=self.resolve(raw)
        self.assertEqual(route.mode,raw.mode)
        self.assertEqual(route.backend_id,raw.backend_id)
        self.assertEqual(bool(route.gpu),bool(raw.gpu))
        self.assertEqual(stage_sources(ROOT,route,'encode'),stage_sources(ROOT,raw,'encode'))

    def test_incompatible_frame_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            row=dict(codec='gzip',storage_dtype='bf16',execution_path='CPU-CPU',frame_format='unknown-format')
            with self.assertRaisesRegex(ValueError,'Raw baseline route is unavailable'):
                baseline_route(ROOT,Path(tmp),row,dict(options={'execution_path':'CPU-CPU'}))

if __name__=='__main__':unittest.main()
