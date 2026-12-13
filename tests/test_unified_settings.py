"""Unified paths, baseline selection and independent scheduler settings."""
from pathlib import Path
import configparser
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark/compression_framework"))
from experiment_config import auto_configuration, configured_path


class UnifiedSettings(unittest.TestCase):
    def test_project_root_paths_and_explicit_baseline(self):
        c = configparser.ConfigParser()
        c.read_dict({"paths": {"input": "data", "raw_output": "output/raw/other", "auto_output": "output/auto/current"},
                     "autoselection": {"baseline": "output/raw/selected", "datasets": "qwen_bf16"},
                     "scheduler": {"cpu_workers": "20"},
                     "autoselection.scheduler": {"cpu_workers": "2", "gpus": "4"}})
        values, scheduler = auto_configuration(c, ROOT)
        self.assertEqual(Path(values["baseline"]), ROOT / "output/raw/selected")
        self.assertEqual(Path(values["output"]), ROOT / "output/auto/current/run")
        self.assertEqual(Path(values["input"]), ROOT / "data")
        self.assertEqual(scheduler["cpu_workers"], "2")
        self.assertEqual(c["scheduler"]["cpu_workers"], "20")

    def test_absolute_path_is_not_prefixed(self):
        c = configparser.ConfigParser()
        c.read_dict({"paths": {"input": str(ROOT / "external-input")}})
        self.assertEqual(configured_path(c, ROOT, "input", "fallback"), ROOT / "external-input")

    def test_missing_datasets_come_from_referenced_raw(self):
        output = ROOT / "benchmark/output"
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            baseline = Path(tmp)
            (baseline / "settings-run.ini").write_text("[benchmark_datasets]\na_bf16.pt=128\na_fp8.pt=256\n")
            c = configparser.ConfigParser()
            c.read_dict({"autoselection": {"baseline": str(baseline)}})
            run, _ = auto_configuration(c, ROOT)
            self.assertEqual(run["datasets"], "a_bf16,a_fp8")
            self.assertEqual(run["round_mode"], "new")


if __name__ == "__main__":
    unittest.main()
