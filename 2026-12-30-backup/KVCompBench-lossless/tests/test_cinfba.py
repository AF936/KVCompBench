"""c∞ba v2 container and GPU round-trip checks that need no benchmark data."""
import importlib.util
import json
import os
from pathlib import Path
import random
import struct
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODEC = ROOT / "benchmark" / "compressors" / "cinfba"
FRAMEWORK = ROOT / "benchmark" / "compression_framework"
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".triton_cache"))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, CODEC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _page(seed=20261215, rows=64, k=1024):
    """BF16 data with mostly normal rows plus forced escape records."""
    rng = random.Random(seed)
    buf = bytearray(rows * k * 2)
    for n in range(rows):
        for block in range(k // 8):
            outlier = block % 11 == 0
            for e in range(8):
                exponent = 62 + rng.randrange(4)
                if outlier and e == block % 8:
                    exponent = 190 + rng.randrange(20)
                sign = rng.randrange(2)
                mantissa = rng.randrange(128)
                struct.pack_into("<H", buf, (n * k + block * 8 + e) * 2,
                                 (sign << 15) | (exponent << 7) | mantissa)
    return bytes(buf)


def _raw_frame(pages, container):
    """Build a legal all-RAW v2 frame without a GPU encoder."""
    total = sum(map(len, pages))
    pages_bytes = sum(64 + len(page) for page in pages)
    pieces = [container.batch_header(len(pages), total, pages_bytes, 0)]
    for page in pages:
        pieces.append(container.page_header(
            container.RAW_FLAG, 0, 0, len(page), len(page), 0, 0))
        pieces.append(page)
    return b"".join(pieces)


class CinfbaContainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = _load("cinfba_container_test_api", "api.py")
        cls.container = _load("cinfba_container_test", "container_v2.py")

    def test_raw_batch_cpu_decode(self):
        pages = [random.Random(3).randbytes(200), b"", random.Random(5).randbytes(4096)]
        frame = _raw_frame(pages, self.container)
        self.assertEqual(self.api.decompress(frame, sum(map(len, pages)), {"dtype": "bf16"}),
                         b"".join(pages))
        self.assertEqual(self.container.decode_v2(frame, sum(map(len, pages))),
                         b"".join(pages))

    def test_removed_cpu_encoder_and_dtype_guard(self):
        with self.assertRaises(NotImplementedError):
            self.api.compress(b"\0" * 4096, {"dtype": "bf16"})
        frame = _raw_frame([b"\0" * 128], self.container)
        with self.assertRaises(ValueError):
            self.api.decompress(frame, 128, {"dtype": "fp32"})

    def test_malformed_frames_are_rejected(self):
        pages = [random.Random(7).randbytes(256), random.Random(9).randbytes(512)]
        frame = _raw_frame(pages, self.container)
        total = sum(map(len, pages))
        with self.assertRaises(ValueError):
            self.api.decompress(frame[:-1], total, {"dtype": "bf16"})
        bad = bytearray(frame)
        bad[0] ^= 0xFF
        with self.assertRaises(ValueError):
            self.api.decompress(bytes(bad), total, {"dtype": "bf16"})
        with self.assertRaises(ValueError):
            self.api.decompress(frame, total - 2, {"dtype": "bf16"})

    def test_gpu_only_route_manifests(self):
        benchmark = json.loads((CODEC / "benchmark.json").read_text(encoding="utf-8"))["cinfba"]
        self.assertEqual(benchmark["execution_path"], "GPU-GPU")
        self.assertEqual(benchmark["file"], "benchmark_backend.py")
        self.assertEqual(benchmark["batch_kind"], "cinfba-row-batch")
        codec = json.loads((CODEC / "codec.json").read_text(encoding="utf-8"))["codecs"][0]
        self.assertEqual(codec["device"], "gpu")
        self.assertEqual(codec["version"], "0.3.0")
        manifest = json.loads((CODEC / "install.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["package"], "cinfba")
        self.assertNotIn("commands", manifest)
        self.assertNotIn("outputs", manifest)


class CinfbaCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import triton  # noqa: F401
        except Exception as error:
            raise unittest.SkipTest("torch/triton unavailable: " + str(error))
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device unavailable")
        cls.torch = torch
        cls.api = _load("cinfba_gpu_test_api", "api.py")
        cls.container = _load("cinfba_gpu_test_container", "container_v2.py")
        cls.backend_module = _load("cinfba_gpu_test_backend", "benchmark_backend.py")

    def test_batched_gpu_round_trip_repaginates_joined_batch(self):
        from batch_decode import BatchDecoder
        from batch_measure import encode_frame

        pages = [
            _page(),
            _page(seed=99) + random.Random(7).randbytes(976),
            # Random BF16 exponents make almost every record escape; the
            # internal page covering this block must fall back to RAW.
            random.Random(7).randbytes(131072),
            random.Random(13).randbytes(130),
            _page(seed=55, rows=64, k=2048),
        ]
        raw = b"".join(pages)
        route = types.SimpleNamespace(
            folder=CODEC, dtype="bf16", mode="GPU-GPU", gpu=None, plugin=None,
            options={"thread_safe": False, "batch_kind": "cinfba-row-batch",
                     "frame_format": "cinfba-batch-v2"},
        )
        runtime = self.backend_module.Backend(route)
        runtime.setup(pages[0])

        frame, _, _ = encode_frame(runtime, raw)
        self.assertFalse(hasattr(runtime, "encode_page_sizes"))
        expected_sizes = [131072] * (len(raw) // 131072)
        if len(raw) % 131072:
            expected_sizes.append(len(raw) % 131072)
        info = self.container.parse_batch(frame, len(raw))
        self.assertEqual([page["raw_bytes"] for page in info["pages"]], expected_sizes)
        self.assertFalse(info["pages"][0]["raw"])
        self.assertTrue(info["pages"][2]["raw"])
        self.assertTrue(info["pages"][-1]["raw"])
        self.assertLess(len(frame), len(raw))
        self.assertEqual(self.container.decode_v2(frame, len(raw)), raw)
        self.assertEqual(self.api.decompress(frame, len(raw), {"dtype": "bf16"}), raw)

        restored, _, kind = BatchDecoder(runtime).submit([frame], [len(raw)]).finish()
        self.assertEqual(kind, "cinfba-row-batch")
        self.assertEqual(restored, [raw])

        # The single-page measure path uses the same internal repagination.
        single, _, _ = encode_frame(runtime, pages[0])
        single_info = self.container.parse_batch(single, len(pages[0]))
        self.assertEqual(len(single_info["pages"]), 1)
        self.assertEqual(self.container.decode_v2(single, len(pages[0])), pages[0])

    def test_all_raw_batch_uses_copy_path(self):
        from batch_decode import BatchDecoder
        from batch_measure import encode_frame
        pages = [b"\0" * 130, b"\1" * 256]
        route = types.SimpleNamespace(
            folder=CODEC, dtype="bf16", mode="GPU-GPU", gpu=None, plugin=None,
            options={"thread_safe": False, "batch_kind": "cinfba-row-batch",
                     "frame_format": "cinfba-batch-v2"},
        )
        runtime = self.backend_module.Backend(route)
        runtime.setup(pages[0])
        raw = b"".join(pages)
        frame, _, _ = encode_frame(runtime, raw)
        info = self.container.parse_batch(frame, len(raw))
        self.assertTrue(all(page["raw"] for page in info["pages"]))
        restored, _, kind = BatchDecoder(runtime).submit([frame], [len(raw)]).finish()
        self.assertEqual(kind, "cinfba-row-batch")
        self.assertEqual(restored, [raw])


if __name__ == "__main__":
    unittest.main()
