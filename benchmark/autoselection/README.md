# Preprocessing selection engine

AutoSelection is an optional preprocessing stage of the unified benchmark. It is not a separate user-facing command.

```bash
python kvbench.py benchmark --mode raw --settings benchmark/settings.txt
python kvbench.py benchmark --mode preprocessing --settings benchmark/settings.txt
```

Both modes use the same native measurement engine. The unified entry point configures resources and output paths, captures the native baseline, manages resume state, and writes the report. Users configure `[preprocessing]` and `[scheduler]`; the generated `search-settings.ini` may contain legacy AutoSelection fields and should not be edited manually.

`results.json` contains native records, preprocessing tables, failure and omission states, and the grouped report data. The viewer needs only this file, and the generated `index.html` renders the same data offline.

Internal CPU/GPU measurement workers, round state, and per-cell verification remain part of the framework. AutoSelection is the name of the selection policy rather than a separate execution pipeline.
