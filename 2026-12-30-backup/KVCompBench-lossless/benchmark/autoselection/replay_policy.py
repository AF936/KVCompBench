"""Evaluate policy thresholds against saved complete measurement tables."""
import argparse
import json
from pathlib import Path
import sqlite3
from adaptive_policy import run_schedule, knee_signature


def replay(table, gain, patience):
    records = table["measurements"]
    successful = [m for m in records if m.get("verify")]
    base = sorted({m["codec"] for m in successful if m["scope"] == "small"})
    configs = {m["config"]: m["family"] for m in successful}
    rows = {(m["dataset"], m["codec"]): {} for m in successful}
    available = {(m["codec"], m["config"], m["scope"]): m for m in successful}
    points = []
    missing = []
    elapsed = 0
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE results(dataset,config,codec,scope)")
    def measure(codec, config, scope):
        nonlocal elapsed
        if db.execute("SELECT 1 FROM results WHERE codec=? AND config=? AND scope=?",
                      (codec, config, scope)).fetchone():
            return
        db.execute("INSERT INTO results VALUES (?,?,?,?)", ("replay", config, codec, scope))
        value = available.get((codec, config, scope))
        if value is None:
            missing.append((codec, config, scope))
            return
        point = dict(value, normalized_cr=value["cr"] / value["raw_cr"],
                     raw_bytes=value["repeats"][0]["original"],
                     throughput=1 / (.5 / value["enc"] + .5 / value["dec"]))
        points.append(point)
        elapsed += value.get("elapsed_seconds", 0)
    run_schedule(db, rows, base, configs, "C", lambda: points, measure, gain, patience)
    return dict(min_gain=gain, patience=patience,
                measured=len(points), missing=missing, known_seconds=elapsed,
                knee=knee_signature(points),
                valid_for_calibration=not missing and all("elapsed_seconds" in m for m in successful))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    print(json.dumps([replay(table, gain, patience) for gain in (0, .01, .02)
                      for patience in (2, 3, 5)], indent=2))


if __name__ == "__main__":
    main()
