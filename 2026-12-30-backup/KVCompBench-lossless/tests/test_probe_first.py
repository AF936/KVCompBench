"""Probe-first ordering: calibration, fallbacks and an unchanged default schedule."""
import configparser
import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmark/autoselection"), str(ROOT / "benchmark/compression_framework")]
import adaptive_policy
import probe_policy
from experiment_config import auto_configuration


def point(config, codec, scope, cr, raw_cr=2.0, enc=100.0, dec=100.0, **extra):
    return dict(config=config, codec=codec, scope=scope, cr=cr, raw_cr=raw_cr,
                normalized_cr=cr / raw_cr, enc=enc, dec=dec, raw_bytes=1.0,
                throughput=1 / (.5 / enc + .5 / dec), **extra)


class Calibration(unittest.TestCase):
    def test_family_median_and_pooled_fallback(self):
        points = [point("channel", "zstd:3", "small", 2.0), point("channel", "zstd:3", "full", 2.4),
                  point("delta", "zstd:3", "small", 2.0), point("delta", "zstd:3", "full", 2.8),
                  point("channel", "lz4", "small", 2.0), point("channel", "lz4", "full", 3.0)]
        table = probe_policy.calibrate(points, "CPU-CPU")
        self.assertEqual(table["pairs"], 3)
        self.assertAlmostEqual(table["families"]["zstd"], 1.3)
        self.assertNotIn("lz4", table["families"])
        self.assertAlmostEqual(probe_policy.factor(table, "lz4"), 1.4)
        self.assertAlmostEqual(probe_policy.factor(table, "unknown"), 1.4)

    def test_no_pairs_calibrates_at_one(self):
        table = probe_policy.calibrate([point("channel", "zstd:3", "small", 2.0)])
        self.assertEqual(table["pairs"], 0)
        self.assertEqual(probe_policy.factor(table, "zstd"), 1.0)

    def test_explicit_file_accepts_route_prefixed_keys(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            path.write_text(json.dumps({"GPU-GPU/nvcomp-zstd": 1.25, "lz4": 0.5}), encoding="utf-8")
            table = probe_policy.load_calibration(path)
        self.assertAlmostEqual(probe_policy.factor(table, "nvcomp-zstd"), 1.25)
        self.assertAlmostEqual(probe_policy.factor(table, "lz4"), 0.5)

    def test_invalid_file_is_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            path.write_text('{"zstd": 0}', encoding="utf-8")
            with self.assertRaises(ValueError):
                probe_policy.load_calibration(path)


class Ranking(unittest.TestCase):
    def test_own_sample_beats_cross_codec_inference(self):
        points = [point("channel", "a", "small", 2.0), point("delta", "a", "small", 2.0),
                  point("xor", "a", "small", 2.8),
                  point("channel", "b", "small", 2.2), point("delta", "b", "small", 3.2),
                  point("xor", "b", "small", 2.1)]
        configs = ["channel", "delta", "xor"]
        heuristic = adaptive_policy.rank(points, configs, "b")
        self.assertEqual(heuristic[0]["config"], "xor")
        ranked = probe_policy.rank_points(points, configs, "b", probe_policy.calibrate(points), None)
        self.assertEqual(ranked[0]["config"], "delta")
        self.assertTrue(all(entry["probe"] for entry in ranked))

    def test_missing_sample_falls_back_to_heuristic_entry(self):
        points = [point("channel", "a", "small", 2.0), point("delta", "a", "small", 2.8),
                  point("channel", "b", "small", 2.4)]
        configs = ["channel", "delta", "xor"]
        entries = {entry["config"]: entry for entry in adaptive_policy.rank(points, configs, "b")}
        ranked = probe_policy.rank_points(
            points, configs, "b", probe_policy.calibrate(points),
            lambda: [entries[config] for config in configs])
        self.assertEqual({entry["config"] for entry in ranked}, set(configs))
        self.assertFalse({entry["config"]: entry["probe"] for entry in ranked}["delta"])
        self.assertTrue({entry["config"]: entry["probe"] for entry in ranked}["channel"])


class ScheduleNeutrality(unittest.TestCase):
    """A ranker that simply returns the heuristic must not alter any decision."""

    SMALL = {"channel": 2.0, "delta": 3.0, "xor": 2.2}
    FULL = {"channel": 2.4, "delta": 3.6, "xor": 2.8}

    def schedule(self, ranker, min_full_tests=5):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE results(dataset,config,codec,scope,value,when_ns)")
        points, sequence = [], []
        measured = set()

        def measure(codec, config, scope):
            if (codec, config, scope) in measured:
                return
            measured.add((codec, config, scope))
            table = self.SMALL if scope == "small" else self.FULL
            points.append(point(config, codec, scope, table[config]))
            db.execute("INSERT INTO results VALUES (?,?,?,?,?,?)",
                       ("ds", config, codec, scope, '{"verify": true}', 1))
            if scope == "full":
                sequence.append((codec, config))

        rows = {("ds", "a"): {}, ("ds", "b"): {}}
        configs = ["channel", "delta", "xor"]
        adaptive_policy.run_schedule(db, rows, ["a"], configs, "C", lambda: points, measure,
                                     ranker=ranker, min_full_tests=min_full_tests)
        return sequence

    def test_identity_ranker_reproduces_default_sequence(self):
        self.assertEqual(self.schedule(None), self.schedule(lambda p, c, codec, h: h()))
        self.assertTrue(self.schedule(None))

    def test_probe_ranker_keeps_every_codec_measured(self):
        sequence = self.schedule(probe_policy.ranker("CPU-CPU", "auto"))
        self.assertEqual({codec for codec, _ in sequence}, {"a", "b"})


class Settings(unittest.TestCase):
    def test_probe_defaults_are_off_and_settings_pass_through(self):
        c = configparser.ConfigParser()
        c.read_dict({"autoselection": {"datasets": "common_deepseek_bf16"}})
        run, _ = auto_configuration(c, ROOT)
        self.assertEqual(run["probe_first"], "false")
        self.assertEqual(run["probe_calibration"], "auto")
        self.assertEqual(run["probe_calibration_file"], "")
        self.assertEqual(run["min_full_tests"], "5")
        c.read_dict({"autoselection": {"datasets": "common_deepseek_bf16", "probe_first": "true",
                                       "probe_calibration": "none", "min_full_tests": "8"}})
        run, _ = auto_configuration(c, ROOT)
        self.assertEqual(run["probe_first"], "true")
        self.assertEqual(run["probe_calibration"], "none")
        self.assertEqual(run["min_full_tests"], "8")


if __name__ == "__main__":
    unittest.main()
