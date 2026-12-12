# Codec process scheduler

The full runner reads this optional section in settings.txt:

```ini
[scheduler]
enabled = false
phase_order = gpu-first
cpu_workers = 2
cpu_cores_per_worker = 1
gpus = auto
```

Enable scheduling to dispatch independent codec processes on Linux. GPU codecs run first by default, one active codec per GPU, with a separate CPU affinity set for each GPU worker. CPU codecs then run on disjoint affinity sets. Set phase_order = cpu-first to reverse the phases. cpu_cores_per_worker must cover cpu_encode_threads. Codec timing and shared encoding stay unchanged; parallel workers can still contend for host memory bandwidth. Compare parallel results with serial results using separate output directories.

gpus accepts auto, visible, or comma-separated GPU indices/full UUIDs. auto selects utilization <=5% and memory usage <=256 MiB. visible requires CUDA_VISIBLE_DEVICES. Every choice respects inherited visibility restrictions. GPU eligibility is checked again before each launch. This check does not reserve a device against other users. No idle GPU produces an error; CPU-only runs never query GPUs.

Use the existing full runner with --settings and a new --output under benchmark/output. Each codec owns workers/<id>/worker.log, settings.ini, journals and frame caches. The parent merges completed workers into result.csv, capabilities and unavailable-codec records, then updates scheduler.json. Combined journals preserve batch annotations. Workers never overwrite result.csv.

Policy, phase order, phase, CPU affinity, GPU UUID and concurrency limits are retained as scheduling provenance, but they do not enter measurement fingerprints. Codec, data, runtime and timing contracts determine reuse. Disabled scheduling leaves serial fingerprints unchanged. Resume with the same command and output; worker journals retain their original fingerprint checks.

scheduler.lock prevents simultaneous schedulers writing the same directory. Normal success, error and interruption release it; errors terminate only children created by that scheduler. Abrupt kills may leave a lock. Check its recorded PID and worker logs before manually removing that specific stale lock. Automatic stale-lock removal is disabled.

A positive integer selects at most that many idle GPUs: `gpus = 2` uses up to two eligible cards, and continues with one if only one is idle. `gpus = auto` uses all eligible cards. No eligible card still causes an error. Use `gpus = ids:2` for GPU index 2 or `gpus = ids:0,2` for explicit indices; a bare positive integer always means a count. Zero is invalid. Selection happens at startup and does not expand when more GPUs become idle.

phase_order accepts gpu-first (default), cpu-first, and simultaneous. GPU-first and CPU-first phases never overlap. It changes scheduling rather than codec batch parameters; order can still affect thermal state, shared load and recorded throughput. The selected order is retained in scheduler.json and worker provenance but does not invalidate algorithm or data identities. Disabled scheduling does not consult this setting and keeps serial measurement identities unchanged.

## Simultaneous CPU and GPU execution

Set `phase_order = simultaneous` with `enabled = true` to launch both resource pools together. CPU concurrency remains capped by cpu_workers, and each selected GPU runs at most one codec at a time. The scheduler reserves cpu_cores_per_worker logical cores for every GPU worker, then assigns disjoint core sets to CPU workers. Therefore (cpu_workers + selected_GPU_count) * cpu_cores_per_worker must fit the allowed CPU affinity. GPU-first and CPU-first retain their existing affinity allocations.

In this mode both CPU and GPU concurrency limits are recorded in every worker's environment, along with affinity, device UUID and mode. Scheduling is provenance only and is excluded from measurement identities. Changing the order, affinity, device UUID or worker counts does not invalidate codec/data identities; timing consumers should filter or stratify performance results by the recorded run condition. Separate cores do not isolate host memory bandwidth, cache, NUMA or PCIe traffic: simultaneous throughput may differ from phased measurements. Use the mode to reduce wall time while retaining its measurement-condition labels.

CSV/report aggregation waits until all active workers in the scheduling group exit, so report generation does not compete with measurements. Worker logs and checkpoints remain independent. An individual worker failure stops only children launched by this scheduler; checkpoints remain available. Disabled scheduling still runs serially and ignores phase_order.
