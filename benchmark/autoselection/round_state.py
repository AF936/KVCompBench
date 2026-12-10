"""Independent experiment rounds with history as a prior, not a measured budget."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression_framework"))
from input_collection import dataset_id, dataset_filename

import json
import re
import statistics
import time
import uuid


def select_round(directory, mode="new", requested=""):
    if mode not in ("new", "resume"):
        raise ValueError("round_mode must be new or resume")
    path = Path(directory) / "rounds.json"
    ledger = json.loads(path.read_text()) if path.exists() else dict(active=None, rounds={})
    identifier = requested.strip() or (uuid.uuid4().hex if mode == "new" else ledger["active"])
    if not identifier or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", identifier) or identifier == "legacy":
        raise ValueError("A valid round_id is required; start a new round before resuming")
    if mode == "new":
        if identifier in ledger["rounds"]:
            raise ValueError("round_id already exists; use round_mode=resume")
        ledger["rounds"][identifier] = dict(started_ns=time.time_ns(), status="running")
    elif identifier not in ledger["rounds"]:
        raise ValueError("Unknown round_id; no round can be resumed")
    ledger["active"] = identifier
    ledger["rounds"][identifier]["status"] = "running"
    temporary = path.with_suffix(".json.next")
    temporary.write_text(json.dumps(ledger, indent=2))
    temporary.replace(path)
    return identifier


def finish_round(directory, identifier, code):
    path = Path(directory) / "rounds.json"
    ledger = json.loads(path.read_text())
    ledger["rounds"][identifier].update(status="complete" if code == 0 else "failed", finished_ns=time.time_ns())
    temporary = path.with_suffix(".json.next")
    temporary.write_text(json.dumps(ledger, indent=2))
    temporary.replace(path)


def check_inputs(db, manifest):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='round_inputs'").fetchone():
        old = db.execute("SELECT identity FROM round_inputs").fetchone()
        identity = json.dumps({name: spec["sha256"] for name, spec in manifest.items()}, sort_keys=True)
        if old and old[0] != identity:
            raise ValueError("Input content changed; use a new raw baseline and lookup-table directory")
    elif db.execute("SELECT 1 FROM sqlite_master WHERE name='cell_identity'").fetchone():
        for dataset, identity in db.execute("SELECT DISTINCT dataset,identity FROM cell_identity"):
            filename = dataset_filename(dataset)
            saved = json.loads(identity).get("baseline", {}).get("input_sha256")
            if saved and filename in manifest and saved != manifest[filename]["sha256"]:
                raise ValueError("Input content changed; use a new raw baseline and lookup-table directory")


class RoundState:
    def __init__(self, db, identifier, manifest):
        self.db = db
        self.identifier = identifier or uuid.uuid4().hex
        check_inputs(db, manifest)
        db.execute("CREATE TABLE IF NOT EXISTS round_inputs(identity)")
        if not db.execute("SELECT 1 FROM round_inputs").fetchone():
            db.execute("INSERT INTO round_inputs VALUES (?)", (json.dumps(
                {name: spec["sha256"] for name, spec in manifest.items()}, sort_keys=True),))
        db.execute("CREATE TABLE IF NOT EXISTS experiment_rounds(id PRIMARY KEY,started_ns,state)")
        db.execute("CREATE TABLE IF NOT EXISTS active_round(id)")
        db.execute("CREATE TABLE IF NOT EXISTS round_records(round_id,dataset,config,codec,scope,value,when_ns,identity,origin_round,"
                   "PRIMARY KEY(round_id,dataset,config,codec,scope))")
        active = db.execute("SELECT id FROM active_round").fetchone()
        previous = active[0] if active else "legacy"
        saved = db.execute("SELECT started_ns,state FROM experiment_rounds WHERE id=?", (self.identifier,)).fetchone()
        self.started_ns = saved[0] if saved else time.time_ns()
        self.state = json.loads(saved[1]) if saved else {}
        if previous != self.identifier:
            self.snapshot(previous)
            # Current full-slice observations start empty. Historical full cells
            # remain in round_records and may only influence prediction.
            db.execute("DELETE FROM results WHERE scope='full'")
            if saved:
                identities = self.identities()
                for record in db.execute("SELECT dataset,config,codec,scope,value,when_ns,identity FROM round_records WHERE round_id=?",
                                         (self.identifier,)).fetchall():
                    key, value, stamp, identity = tuple(record[:4]), record[4], record[5], record[6]
                    if json.loads(value).get("verify") and identities.get(key) == identity:
                        db.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?)", (*key, value, stamp))
        if saved:
            present = {tuple(r[:4]) for r in db.execute("SELECT * FROM results WHERE scope='full'")}
            missing = {r[0] for r in db.execute(
                "SELECT DISTINCT codec,dataset,config,scope FROM round_records WHERE round_id=? AND scope='full'",
                (self.identifier,)) if (r[1], r[2], r[0], r[3]) not in present}
            if missing:
                self.state["b_complete"] = [c for c in self.state.get("b_complete", []) if c not in missing]
                self.state.update(c_complete=False, c_stale=0)
        db.execute("INSERT OR REPLACE INTO experiment_rounds VALUES (?,?,?)",
                   (self.identifier, self.started_ns, json.dumps(self.state)))
        db.execute("DELETE FROM active_round")
        db.execute("INSERT INTO active_round VALUES (?)", (self.identifier,))
        self.snapshot(self.identifier)
        db.commit()

    def identities(self):
        return {tuple(r[:4]): json.dumps(json.loads(r[4]), sort_keys=True)
                for r in self.db.execute("SELECT * FROM cell_identity")}

    def snapshot(self, identifier):
        identities = self.identities()
        for record in self.db.execute("SELECT * FROM results").fetchall():
            key = tuple(record[:4])
            identity = identities.get(key)
            origin = self.db.execute("SELECT origin_round FROM round_records WHERE dataset=? AND config=? AND codec=? AND scope=? AND when_ns=? LIMIT 1",
                                     (*key, record[5])).fetchone()
            self.db.execute("INSERT OR REPLACE INTO round_records VALUES (?,?,?,?,?,?,?,?,?)",
                            (identifier, *record, identity, origin[0] if origin else identifier))

    def measured(self, key):
        row = self.db.execute("SELECT value,when_ns FROM results WHERE dataset=? AND config=? AND codec=? AND scope=?", key).fetchone()
        return row is not None and (key[3] == "small" or self.db.execute(
            "SELECT 1 FROM round_records WHERE round_id=? AND dataset=? AND config=? AND codec=? AND scope=? AND when_ns=?",
            (self.identifier, *key, row[1])).fetchone() is not None)

    def store(self, key, result):
        stamp = time.time_ns()
        value = json.dumps(result)
        identity = self.identities().get(tuple(key))
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?)", (*key, value, stamp))
            self.db.execute("INSERT OR REPLACE INTO round_records VALUES (?,?,?,?,?,?,?,?,?)",
                            (self.identifier, *key, value, stamp, identity, self.identifier))

    def progress(self, values=None):
        if values is not None:
            self.state = dict(values)
            with self.db:
                self.db.execute("UPDATE experiment_rounds SET state=? WHERE id=?", (json.dumps(self.state), self.identifier))
        return dict(self.state)

    def prior_points(self, current, rows, weight, configs):
        identities = self.identities()
        seen = {(p["config"], p["codec"]) for p in current if p["scope"] == "full"}
        groups, selected = {}, set()
        for record in self.db.execute("SELECT dataset,config,codec,scope,value,when_ns,identity FROM round_records WHERE round_id!=? AND scope='full' ORDER BY when_ns DESC",
                                      (self.identifier,)):
            dataset, config, codec, scope, value, stamp, identity = record
            key = dataset, config, codec, scope
            if key in selected or (config, codec) in seen or config not in configs or (dataset, codec) not in rows:
                continue
            if identity != identities.get(key):
                continue
            result = json.loads(value)
            if not result.get("verify"):
                continue
            selected.add(key)
            groups.setdefault((config, codec), {})[dataset] = result
        priors = []
        for (config, codec), values in groups.items():
            if set(values) != {ds for ds, name in rows if name == codec}:
                continue
            cr = statistics.median(v["cr"] for v in values.values())
            raw_cr = statistics.median(float(rows[ds, codec]["compression_ratio"]) for ds in values)
            size = sum(v["repeats"][0]["original"] for v in values.values())
            enc = size / sum(v["repeats"][0]["original"] / v["enc"] for v in values.values())
            dec = size / sum(v["repeats"][0]["original"] / v["dec"] for v in values.values())
            priors.append(dict(config=config, codec=codec, scope="full", historical=True,
                               cr=cr, raw_cr=raw_cr, normalized_cr=cr/raw_cr, raw_bytes=size,
                               enc=enc, dec=dec, throughput=1/(weight/enc+(1-weight)/dec)))
        return list(current) + priors
