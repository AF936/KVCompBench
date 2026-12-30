"""AutoSelection warmup lifetime and selective checkpoint reuse regressions."""
import contextlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "benchmark/autoselection"
sys.path[:0] = [str(CODE), str(ROOT / "benchmark/compression_framework")]
import cell_identity


class WarmupLifetime(unittest.TestCase):
    def test_warmup_is_released_before_full_batch_preparation(self):
        import batch_decode

        class Buffer:
            pass

        class Array:
            def numel(self):
                return 4

            def copy_(self, *args, **kwargs):
                pass

            def numpy(self):
                return self

            def tobytes(self):
                return b"abcd"

        stream = types.SimpleNamespace(synchronize=lambda: None)
        cuda = types.SimpleNamespace(
            stream=lambda _: contextlib.nullcontext(), empty_cache=lambda: None)
        torch = types.SimpleNamespace(cuda=cuda, uint8="uint8",
                                      cat=lambda _: Array(), empty=lambda *a, **kw: Array())
        references, batches, calls = [], [], []

        def prepare(frames, sizes):
            self.assertFalse(any(ref() is not None for ref in references),
                             "A previous full-batch allocation is still live")
            buffer = Buffer()
            references.append(weakref.ref(buffer))
            batches.append(tuple(sizes))

            def call():
                calls.append(buffer)
                calls.clear()
                return None

            return {"call": call, "finish": lambda _: [Array()]}

        runtime = types.SimpleNamespace(stream=stream, prepare_decode=prepare,
            decode_signature=lambda sizes: tuple(sizes),
            validate_decoded=lambda parts, prepared: self.assertEqual(parts, [b"ab", b"cd"]),
            route=types.SimpleNamespace(options={"batch_kind": "official-merged-batch"}))
        spec = importlib.util.spec_from_file_location("memory_decoder_test", CODE / "memory_decode.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": torch}), patch.object(
                batch_decode, "gpu_call", new=lambda call, stream: (call(), .125)), patch.object(
                cuda, "empty_cache", wraps=cuda.empty_cache) as release:
            spec.loader.exec_module(module)
            decoder = module.MemoryDecoder(runtime)
            for _ in range(2):
                self.assertEqual(decoder.submit([b"frame"], [2, 2]).finish(),
                                 ([b"ab", b"cd"], .125, "official-merged-batch"))
            self.assertEqual(batches, [(2, 2)] * 3)  # one warmup, two timed batches
            release.assert_called_once()


class CellReuse(unittest.TestCase):
    def test_every_preprocessor_preserves_arbitrary_bf16_bits(self):
        from autoselect import transform
        from preprocessing_configs import CONFIGS
        import numpy as np
        raw = np.arange(65536, dtype="<u2").tobytes()
        for config in CONFIGS:
            with self.subTest(config=config):
                encoded = transform(raw, config, len(raw), 16, 2)
                decoded = transform(encoded, config, len(raw), 16, 2, inverse=True)
                self.assertEqual(decoded, raw)

    def test_changed_cell_is_archived_while_unrelated_cell_is_reused(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE results(dataset,config,codec,scope,value,when_ns)")
        db.execute("CREATE TABLE schedule(event)")
        keys = [("qwen", "channel", codec, "full") for codec in ("splitzip", "zstd:3")]
        expected = {key: {"contract": "old"} for key in keys}
        cell_identity.reconcile(db, expected)
        for key in keys:
            db.execute("INSERT INTO results VALUES (?,?,?,?,?,?)", (*key, '{"verify":true}', 1))
        expected[keys[0]] = {"contract": "new"}
        counts = cell_identity.reconcile(db, expected)
        self.assertEqual(counts, dict(reused=1, invalidated=1, failed=0))
        self.assertEqual(db.execute("SELECT codec FROM results").fetchall(), [("zstd:3",)])
        self.assertEqual(db.execute("SELECT codec,reason FROM invalidated_cells").fetchall(),
                         [("splitzip", "contract changed")])

    def test_composite_method_survives_json_roundtrip(self):
        contract = cell_identity.method_contract(CODE, "channel-xor-bitplanes")
        self.assertEqual(contract, json.loads(json.dumps(contract)))

    def test_small_cell_reuses_across_scheduling_but_full_cell_does_not(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE results(dataset,config,codec,scope,value,when_ns)")
        db.execute("CREATE TABLE schedule(event)")
        keys = [("qwen", "channel", "zstd:3", "small"), ("qwen", "channel", "zstd:3", "full")]
        contract = dict(schema="s", baseline={"input_sha256": "x"}, scheduling={"gpu_uuid": "old"})
        expected = {key: dict(contract, sampling=dict(scope=key[3])) for key in keys}
        cell_identity.reconcile(db, expected)
        for key in keys:
            db.execute("INSERT INTO results VALUES (?,?,?,?,?,?)", (*key, '{"verify":true}', 1))
        changed = {key: dict(value, scheduling={"gpu_uuid": "new"})
                   for key, value in expected.items()}
        counts = cell_identity.reconcile(db, changed)
        self.assertEqual(counts, dict(reused=1, invalidated=1, failed=0))
        self.assertEqual(db.execute("SELECT scope FROM results").fetchall(), [("small",)])
        self.assertEqual(db.execute("SELECT scope,reason FROM invalidated_cells").fetchall(),
                         [("full", "contract changed")])
        saved = json.loads(db.execute(
            "SELECT identity FROM cell_identity WHERE scope='small'").fetchone()[0])
        self.assertEqual(saved["scheduling"], {"gpu_uuid": "old"})

    def test_memory_helper_change_only_invalidates_splitzip(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("autoselect_gpu.py", "measurement_worker.py", "memory_decode.py"):
                (folder / name).write_text((CODE / name).read_text(encoding="utf-8"), encoding="utf-8")
            old = {codec: cell_identity.measurement_contract(folder, "GPU-GPU", codec)
                   for codec in ("splitzip", "nvcomp-zstd")}
            helper = folder / "memory_decode.py"
            helper.write_text(helper.read_text().replace("torch.cuda.empty_cache()", "pass"))
            self.assertNotEqual(old["splitzip"], cell_identity.measurement_contract(folder, "GPU-GPU", "splitzip"))
            self.assertEqual(old["nvcomp-zstd"], cell_identity.measurement_contract(folder, "GPU-GPU", "nvcomp-zstd"))


if __name__ == "__main__":
    unittest.main()
