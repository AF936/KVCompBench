"""Fingerprint-v2 keeps reproducibility contracts without scheduler noise."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "benchmark/autoselection"),
    str(ROOT / "benchmark/compression_framework"),
]
import cell_identity
from baseline_config import baseline_fingerprint
from measurement_identity import identity_environment


class EnvironmentIdentity(unittest.TestCase):
    def test_only_portable_runtime_fields_remain(self):
        environment = {
            "python": "3.10.12",
            "torch": "2.9.1",
            "numpy": "2.2.0",
            "cuda": "13.0",
            "architecture": "x86_64",
            "capability": [12, 0],
            "scheduling": {
                "phase_order": "simultaneous",
                "gpu_uuid": "GPU-a",
                "cpu_affinity": [0, 1],
                "workers": 20,
                "threads": 4,
            },
            "hostname": "shared-node",
            "cpu": "model-name",
            "device": "cuda:0",
        }
        self.assertEqual(identity_environment(environment), {
            "python": "3.10.12",
            "torch": "2.9.1",
            "numpy": "2.2.0",
            "cuda": "13.0",
            "architecture": "x86_64",
            "capability": [12, 0],
        })

    def test_runtime_version_remains_an_identity_dependency(self):
        self.assertNotEqual(
            identity_environment({"python": "3.10.12", "torch": "2.9.1"}),
            identity_environment({"python": "3.10.12", "torch": "2.10.0"}),
        )


class BaselineIdentity(unittest.TestCase):
    def write_baseline(self, folder, rows):
        fields = ["dataset", "execution_path", "codec", "job_fingerprint",
                  "encode_mib_s", "decode_mib_s"]
        (folder / "result.csv").write_text("", encoding="utf-8")
        with (folder / "result.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_row_order_and_timings_do_not_change_baseline_identity(self):
        rows = [
            dict(dataset="deepseek", execution_path="CPU-CPU", codec="gzip",
                 job_fingerprint="a", encode_mib_s="10", decode_mib_s="20"),
            dict(dataset="qwen", execution_path="GPU-GPU", codec="zstd",
                 job_fingerprint="b", encode_mib_s="30", decode_mib_s="40"),
        ]
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            self.write_baseline(Path(first), rows)
            changed = [dict(row) for row in rows]
            changed[0]["encode_mib_s"] = "999"
            changed[1]["decode_mib_s"] = "888"
            self.write_baseline(Path(second), [changed[1], changed[0]])
            self.assertEqual(baseline_fingerprint(Path(first)),
                             baseline_fingerprint(Path(second)))

    def test_job_selection_remains_part_of_baseline_identity(self):
        row = dict(dataset="deepseek", execution_path="CPU-CPU", codec="gzip",
                   job_fingerprint="a", encode_mib_s="10", decode_mib_s="20")
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            self.write_baseline(Path(first), [row])
            changed = dict(row, job_fingerprint="b")
            self.write_baseline(Path(second), [changed])
            self.assertNotEqual(baseline_fingerprint(Path(first)),
                                baseline_fingerprint(Path(second)))


class CellIdentity(unittest.TestCase):
    def identity(self, **overrides):
        baseline = overrides.pop("baseline", dict(
            schema="autoselection-baseline-v2",
            job_fingerprint="job",
            input_sha256="input",
            data_id="data",
            encode_id="encode",
            id="baseline-id",
        ))
        values = dict(
            baseline=baseline,
            preprocessing={"config": "delta", "implementation": "preprocess"},
            measurement="measurement",
            sampling={"scope": "small", "count": 8},
            repeats=2,
            run_condition={"phase_order": "simultaneous", "gpu_uuid": "GPU-a"},
        )
        values.update(overrides)
        return cell_identity.build_cell_identity(**values)

    def test_run_condition_is_metadata_not_reuse_identity(self):
        first = self.identity()
        second = self.identity(run_condition={
            "phase_order": "gpu-first", "gpu_uuid": "GPU-b", "cpu_affinity": [8, 9],
        })
        self.assertEqual(first["cell_id"], second["cell_id"])
        self.assertEqual(first["run_condition"], {
            "phase_order": "simultaneous", "gpu_uuid": "GPU-a",
        })
        self.assertEqual(cell_identity.comparable(first, "full"), {
            "schema": "autoselection-cell-v2", "cell_id": first["cell_id"],
        })

    def test_preprocessing_and_measurement_changes_invalidate_cell(self):
        original = self.identity()
        preprocessing = self.identity(preprocessing={
            "config": "delta", "implementation": "preprocess-v2",
        })
        measurement = self.identity(measurement="measurement-v2")
        baseline = self.identity(baseline=dict(
            schema="autoselection-baseline-v2",
            job_fingerprint="job",
            input_sha256="input",
            data_id="data",
            encode_id="encode",
            id="baseline-v2",
        ))
        self.assertEqual(len({
            original["cell_id"], preprocessing["cell_id"],
            measurement["cell_id"], baseline["cell_id"],
        }), 4)

    def test_report_skips_tables_for_datasets_absent_from_current_baseline(self):
        with tempfile.TemporaryDirectory() as baseline_tmp, tempfile.TemporaryDirectory() as run_tmp:
            baseline = Path(baseline_tmp)
            (baseline / "result.csv").write_text(
                "dataset,execution_path,codec,job_fingerprint\n"
                "deepseek,GPU-GPU,gzip,job-a\n",
                encoding="utf-8",
            )
            old_table = Path(run_tmp) / "GPU-GPU" / "common_deepseek"
            old_table.mkdir(parents=True)
            (old_table / "table.json").write_text(json.dumps({"measurements": []}),
                                                  encoding="utf-8")
            # The missing progress database would fail if this old table were not filtered.
            cell_identity.check_report(Path(run_tmp), baseline)


if __name__ == "__main__":
    unittest.main()
