"""Historical records must not satisfy a new round's B/C measurements."""
from pathlib import Path
import json
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "benchmark/autoselection"
sys.path.insert(0, str(CODE))
from round_state import RoundState, select_round, check_inputs
from adaptive_policy import run_schedule


class Rounds(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE results(dataset,config,codec,scope,value,when_ns, PRIMARY KEY(dataset,config,codec,scope))")
        self.db.execute("CREATE TABLE cell_identity(dataset,config,codec,scope,identity,PRIMARY KEY(dataset,config,codec,scope))")
        self.manifest = {"ds.pt": {"sha256": "input-sha"}}
        self.configs = ["a", "b", "c", "d", "e"]
        self.rows = {("ds", codec): dict(compression_ratio="1") for codec in ("base", "target")}
        for codec in ("base", "target"):
            for config in self.configs:
                for scope in ("small", "full"):
                    self.db.execute("INSERT INTO cell_identity VALUES (?,?,?,?,?)",
                                    ("ds", config, codec, scope, '{"valid":true}'))

    def value(self, cr=2, verify=True):
        return dict(verify=verify, cr=cr, enc=10, dec=10,
                    repeats=[dict(original=100, compressed=100/cr)])

    def legacy(self, config, codec, scope, cr=2):
        self.db.execute("INSERT INTO results VALUES (?,?,?,?,?,?)",
                        ("ds", config, codec, scope, json.dumps(self.value(cr)), 1))

    def points(self):
        return [dict(config=config, codec=codec, scope=scope, cr=(v:=json.loads(value))["cr"],
                     raw_cr=1, normalized_cr=v["cr"], enc=v["enc"], dec=v["dec"], throughput=10, raw_bytes=100)
                for config, codec, scope, value in self.db.execute("SELECT config,codec,scope,value FROM results")
                if json.loads(value).get("verify")]

    def test_new_round_retains_history_but_remeasures_selected_full_cells(self):
        for config in self.configs:
            self.legacy(config, "base", "small")
            self.legacy(config, "target", "full")
        round_state = RoundState(self.db, "r1", self.manifest)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM results WHERE scope='full'").fetchone()[0], 0)
        self.assertTrue(round_state.measured(("ds", "a", "base", "small")))
        self.assertFalse(round_state.measured(("ds", "a", "target", "full")))
        self.assertEqual(len(round_state.prior_points(self.points(), self.rows, .5, self.configs)), 10)
        calls = []
        def measure(codec, config, scope):
            key = "ds", config, codec, scope
            if not round_state.measured(key):
                # Stage A covers every codec/configuration pair with a small
                # sample; only the full-slice budget of stage B is asserted here.
                if scope == "full":
                    calls.append(key)
                round_state.store(key, self.value())
        with patch("adaptive_policy.enters_frontier", return_value=True):
            run_schedule(self.db, self.rows, ["base"], self.configs, "B", self.points, measure,
                get_prediction_points=lambda: round_state.prior_points(self.points(), self.rows, .5, self.configs), progress=round_state)
        self.assertEqual(len(calls), 5)
        self.assertTrue(all(k[2:] == ("target", "full") for k in calls))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM round_records WHERE round_id='legacy' AND scope='full'").fetchone()[0], 5)

    def test_resume_same_round_keeps_budget_and_successful_measurements(self):
        state = RoundState(self.db, "r1", self.manifest)
        state.store(("ds", "a", "target", "full"), self.value())
        state.progress(dict(b_complete=["target"], c_stale=2))
        resumed = RoundState(self.db, "r1", self.manifest)
        self.assertTrue(resumed.measured(("ds", "a", "target", "full")))
        self.assertEqual(resumed.started_ns, state.started_ns)
        self.assertEqual(resumed.progress()["c_stale"], 2)
        full_calls = []
        def measure(codec, config, scope):
            if scope == "full":
                full_calls.append((codec, config))
        run_schedule(self.db, self.rows, ["base"], self.configs, "B", self.points, measure, progress=resumed)
        self.assertEqual(full_calls, [])

    def test_next_round_has_fresh_budget_and_preserves_each_round_value(self):
        first = RoundState(self.db, "r1", self.manifest)
        key = "ds", "a", "target", "full"
        first.store(key, self.value(2))
        second = RoundState(self.db, "r2", self.manifest)
        self.assertFalse(second.measured(key))
        self.assertEqual(second.progress(), {})
        second.store(key, self.value(3))
        history = self.db.execute("SELECT round_id,value FROM round_records WHERE codec='target' AND scope='full' ORDER BY round_id").fetchall()
        self.assertEqual([(r, json.loads(v)["cr"]) for r,v in history], [("r1",2),("r2",3)])

    def test_historical_frontier_cannot_prevent_first_stage_c_measurement(self):
        self.legacy("a", "base", "full", cr=1000)
        state = RoundState(self.db, "r1", self.manifest)
        rows = {("ds", "base"): dict(compression_ratio="1")}
        calls = []
        def measure(codec, config, scope):
            key = "ds", config, codec, scope
            if not state.measured(key):
                state.store(key, self.value(1.1))
                if scope == "full":
                    calls.append(key)
        run_schedule(self.db, rows, ["base"], ["a"], "C", self.points, measure,
            get_prediction_points=lambda: state.prior_points(self.points(), rows, .5, ["a"]), progress=state)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len([p for p in self.points() if p["scope"]=="full"]), 1)

    def test_failed_resume_cell_is_retried_and_completed_codec_reopened(self):
        state = RoundState(self.db, "r1", self.manifest)
        key = "ds", "a", "target", "full"
        state.store(key, self.value(verify=False))
        state.progress(dict(b_complete=["target"], c_complete=True))
        # Compatibility reconciliation removes failed active records before resume.
        self.db.execute("DELETE FROM results WHERE scope='full'")
        resumed = RoundState(self.db, "r1", self.manifest)
        self.assertFalse(resumed.measured(key))
        self.assertEqual(resumed.progress()["b_complete"], [])
        self.assertFalse(resumed.progress()["c_complete"])

    def test_changed_input_requires_another_table(self):
        RoundState(self.db, "r1", self.manifest)
        with self.assertRaisesRegex(ValueError, "Input content changed"):
            check_inputs(self.db, {"ds.pt": {"sha256": "different"}})

    def test_round_selection_new_and_explicit_resume(self):
        output = ROOT / "benchmark/output"
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            first = select_round(tmp)
            self.assertEqual(select_round(tmp, "resume"), first)
            second = select_round(tmp)
            self.assertNotEqual(second, first)
            self.assertEqual(select_round(tmp, "resume", first), first)
            with self.assertRaises(ValueError):
                select_round(tmp, "new", first)


if __name__ == "__main__":
    unittest.main()
