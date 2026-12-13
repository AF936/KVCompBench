# Submission layout

Leaderboard entries are immutable result snapshots. Each submission directory
contains:

```text
submission-id/
  profile.json
  environment.json
  command.txt
  result-records.jsonl
  summary.json
  checksums.sha256
```

The snapshot must reference catalog dataset IDs, codec card IDs and a benchmark
profile. Timings from different profiles are kept in separate tables. Sampled,
validation-only and full-input results must not share a ranking.

The repository does not currently publish a live leaderboard endpoint. This
layout is the stable format for future static and community-maintained rankings.

The machine-readable form and starting point are
`../schemas/submission.schema.json` and `../templates/submission.json`.
