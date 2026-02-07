# Cluster-Wide Health Monitor

Detects zombie subprocess accumulation, thread leaks, and file descriptor
exhaustion across all training nodes. Runs as a separate Ray job alongside
training — one lightweight actor per node, coordinated by a single driver.

Built to catch the freeze bug where `code_gen` scoring spawns subprocesses
that never get reaped, accumulating zombies and stuck `do_wait` threads until
the node hangs.

## 1. Usage Guide

### Prerequisites

- `psutil` installed in the training container (usually pre-installed)
- Ray cluster running (the monitor connects via `ray.init(address="auto")`)
- Shared PFS mounted at `/root/myCodeLab/` (all pods can read/write logs)

### Quick Start

```bash
# One-shot check from any pod:
python3 /root/myCodeLab/host/verl/plans/thread_safe_timeout/cluster_monitor/run.py \
    --one-shot

# Continuous monitoring as a Ray job (non-blocking):
ray job submit --no-wait -- \
    python3 /root/myCodeLab/host/verl/plans/thread_safe_timeout/cluster_monitor/run.py \
    --interval 30
```

### Typical Workflow

```bash
# 1. Start training jobs
./lf.sh 30 31 60 61

# 2. Start monitor (separate Ray job, runs indefinitely)
ray job submit --no-wait -- \
    python3 /root/myCodeLab/host/verl/plans/thread_safe_timeout/cluster_monitor/run.py \
    --interval 30

# 3. Watch live output via Ray job logs
ray job logs <monitor_job_id> --follow

# 4. Or tail the log file directly (from any pod)
tail -f /root/myCodeLab/host/verl/logs/health_monitor/cluster.log

# 5. Check a specific node's detailed dump
cat /root/myCodeLab/host/verl/logs/health_monitor/node_gpu-node-07.log

# 6. Stop the monitor
ray job stop <monitor_job_id>
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--interval` | `30` | Seconds between health check rounds |
| `--collect-timeout` | `20` | Seconds to wait for node responses per round |
| `--log-dir` | `/root/myCodeLab/host/verl/logs/health_monitor` | Log output directory (shared PFS) |
| `--one-shot` | off | Run one check round and exit |
| `--thresholds` | (defaults) | JSON string to override alert thresholds |

### Threshold Overrides

Default thresholds and how to customize them:

```bash
# Defaults:
#   max_zombies=10, max_threads_per_proc=200, max_do_wait_threads=10,
#   max_forked_children=20, max_total_fds=50000

# Tighten zombie detection:
python3 .../run.py --thresholds '{"max_zombies": 5}'

# Multiple overrides:
python3 .../run.py --thresholds '{"max_zombies": 5, "max_do_wait_threads": 5}'
```

### Reading the Output

**Healthy cluster** (quiet, one line per round):
```
[11:44:30] CLUSTER HEALTH | 64/64 nodes | all healthy
```

**Alert detected** (per-node detail + pointer to full dump):
```
[11:45:30] CLUSTER HEALTH | 64/64 nodes | 1 ALERT
  [ALRT] gpu-node-07         6.193.120.66     | zombie=23  thr=312   max_thr=247 (pid=13517) do_wait=18  forked=35   fds=2104   | ZOMBIES=23; HIGH THREAD COUNT=247(pid=13517); 18 THREADS IN do_wait
  -> Detail in /root/myCodeLab/host/verl/logs/health_monitor/node_gpu-node-07.log
```

**Unresponsive node** (actor didn't reply within `--collect-timeout`):
```
[11:46:00] CLUSTER HEALTH | 63/64 nodes | 1 UNRESPONSIVE
  [UNRESPONSIVE] node_id=a3f7c9e1b2d4... ip=6.193.120.99 (no response in 20s)
```

### Log Files

All on shared PFS, readable from any pod:

```
/root/myCodeLab/host/verl/logs/health_monitor/
  cluster.log            # Central aggregated log (every round, all nodes)
  node_gpu-node-01.log   # Per-node log (OK summaries at DEBUG, alerts + full dumps at WARNING)
  node_gpu-node-02.log
  ...
```

The central `cluster.log` mirrors stdout — same content you see via
`ray job logs`. Per-node logs contain the detailed diagnostic dumps
(process tree, thread detail, zombie list, FD counts, wchan summary)
that only get generated when a node is unhealthy.


## 2. Design Manual

### Package Layout

```
cluster_monitor/
  __init__.py           Exports: AlertThresholds, HealthReport, ClusterHealthMonitor
  run.py                Standalone entry point (python3 .../run.py, no -m needed)
  health_report.py      AlertThresholds + HealthReport dataclasses
  health_metrics.py     Per-node metric collection (psutil + /proc)
  node_monitor.py       @ray.remote NodeHealthMonitor actor
  cluster_monitor.py    ClusterHealthMonitor coordinator class
```

### Dependency Graph

```
run.py
  imports cluster_monitor.ClusterHealthMonitor
  imports cluster_monitor.AlertThresholds

cluster_monitor.py
  imports health_report.AlertThresholds, HealthReport
  imports node_monitor.NodeHealthMonitor

node_monitor.py
  imports health_metrics.collect_node_health, generate_detailed_report
  imports health_report.AlertThresholds

health_metrics.py
  imports health_report.AlertThresholds, HealthReport
  imports psutil (external)

health_report.py
  (no internal dependencies)
```

### How `run.py` Works Without `-m`

`run.py` manipulates `sys.path` at the top:

```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

This adds `thread_safe_timeout/` (the parent of `cluster_monitor/`) to the
Python path. After that, `from cluster_monitor.cluster_monitor import ...`
resolves as an absolute import. No `__init__.py` needed in parent directories,
no `pip install`, no `-m` flag.

### Architecture: Driver + Per-Node Actors

```
Driver process (ClusterHealthMonitor)          ← runs wherever Ray schedules it
  │
  │  ray.nodes() → discover all 64 alive nodes
  │  Deploy one NodeHealthMonitor actor per node
  │
  │  Every <interval> seconds:
  │    actor.health_check.remote() for all actors
  │    ray.wait(futures, timeout=<collect_timeout>)
  │    Print summary to stdout + cluster.log
  │    Re-discover nodes (pick up new, drop dead)
  │
  ├── NodeHealthMonitor @ pod-1   (Ray actor, num_cpus=0.1, pinned)
  ├── NodeHealthMonitor @ pod-2
  ├── ...
  └── NodeHealthMonitor @ pod-64
```

The monitor is job-agnostic. It uses `ray.nodes()` to discover ALL alive nodes
in the Ray cluster. If you run 4 training jobs on 64 nodes, the monitor covers
all 64 automatically — no per-job configuration needed.

### Actor Deployment Details

Each `NodeHealthMonitor` actor is created with:

- **`num_cpus=0.1`** — negligible resource cost (64 actors = 6.4 CPUs total,
  vs 64 x 8 GPUs for training). Does not interfere with training scheduling.
- **`NodeAffinitySchedulingStrategy(node_id=..., soft=False)`** — hard-pinned
  to a specific node. Guarantees the actor runs ON the node it monitors, so
  `psutil` and `/proc` reads reflect that node's state.
- **`lifetime="detached"`** — actors survive driver restarts. If you stop and
  re-run the monitor, `ray.get_actor()` reattaches to existing actors instead
  of creating duplicates.
- **`name=f"health_{nid[:12]}"`** — deterministic naming for reattachment.

### Data Flow Per Health Check Round

```
1. Driver calls actor.health_check.remote() on all N actors (parallel)
2. ray.wait(futures, timeout=collect_timeout) — collects results
3. For each responding actor:
   a. Actor runs collect_node_health():
      - count_zombies()              → psutil.process_iter, check status=="zombie"
      - count_forked_python_children() → python-parented-by-python processes
      - get_python_thread_stats()    → total threads, max-thread process
      - count_do_wait_threads()      → /proc/[pid]/task/[tid]/wchan == "do_wait"
      - count_total_fds()            → len(/proc/[pid]/fd) across all python procs
   b. Evaluate against AlertThresholds → set is_healthy, populate alerts[]
   c. If unhealthy: generate_detailed_report() → full diagnostic dump
   d. Log to per-node file (node_{hostname}.log)
   e. Return HealthReport as dict (dataclasses.asdict for Ray serialization)
4. Driver classifies responses: healthy / alert / unresponsive
5. Driver prints summary to stdout and writes to cluster.log
6. For alert nodes: log pointer to per-node detail file
```

### What Each Metric Catches

| Metric | Threshold | Symptom |
|--------|-----------|---------|
| `zombie_count` | `max_zombies=10` | Unreaped `code_gen` subprocesses (killed but parent didn't `wait()`) |
| `max_threads_count` | `max_threads_per_proc=200` | Abandoned daemon threads from `_run_score_with_timeout` accumulating |
| `do_wait_count` | `max_do_wait_threads=10` | Threads stuck in `p.join()` waiting for subprocess that won't exit |
| `forked_children_count` | `max_forked_children=20` | `multiprocessing.Manager` servers or `code_gen` child processes still alive |
| `total_fd_count` | `max_total_fds=50000` | FD exhaustion from leaked pipes/sockets (Manager IPC, subprocess stdin/stdout) |

### Detailed Report Sections

When a node is unhealthy, `generate_detailed_report()` produces the same
diagnostic dump as `diagnose_hang.py` (6 sections):

1. **Process tree** — htop-style tree rooted at ray/verl processes.
   Shows PID, thread count, RSS, FD count, zombie flags.
2. **Per-thread detail** — every thread for python processes with >20 threads.
   Includes TID, thread name, state, wchan, age, CPU time. Marks stuck threads
   (`do_wait` > 2min, `futex`/`poll` > 5min with 0 CPU).
3. **Zombies** — all zombie processes with PID, PPID, age, parent cmdline.
4. **Forked children** — python-parented-by-python processes (Manager servers,
   `code_gen` subprocesses).
5. **FD counts** — per-process FD counts sorted descending, system-wide limits.
6. **Wchan summary** — kernel wait channel histogram across all python threads,
   annotated (do_wait = p.join, futex = lock, ep_poll = asyncio, etc).

### Relation to `diagnose_hang.py`

`health_metrics.py` is a refactored extraction of `diagnose_hang.py`. The key
difference: `diagnose_hang.py` prints to stdout and is meant for manual
one-shot use on a single node. `health_metrics.py` returns data structures
and strings, designed for programmatic use inside Ray actors.

Shared helpers copied verbatim:

| Function | Purpose |
|----------|---------|
| `read_proc(path, default)` | Safe `/proc` file read |
| `get_thread_info(pid)` | Per-thread info from `/proc/[pid]/task/` |
| `fmt_duration(seconds)` | Format as "5m30s" |
| `count_fds(pid)` | Count from `/proc/[pid]/fd` |
| `is_python(proc)` | Check if process is python |
| `get_cmdline_str(proc, maxlen)` | Get truncated command line |

### Node Discovery and Lifecycle

The driver's `deploy_monitors()` method runs every loop iteration:

1. **Discover**: `ray.nodes()` returns all nodes the Ray GCS knows about.
   Filter to `Alive=True` and `CPU > 0` (skip head-only nodes).
2. **Reattach**: For nodes already in `self.monitors`, skip.
   For nodes with a known actor name, try `ray.get_actor()` first.
3. **Deploy**: Create new `NodeHealthMonitor` actor if no existing one found.
4. **Cleanup**: Nodes in `self.monitors` but not in `ray.nodes()` alive set
   are dead — `ray.kill()` the actor and remove from tracking dict.

This means the monitor automatically adapts to:
- Nodes joining the cluster (new pods scheduled)
- Nodes leaving the cluster (pods evicted, preempted)
- Monitor restarts (reattaches to detached actors)

### Resource Footprint

- 64 actors x 0.1 CPU = 6.4 CPUs total (negligible vs training workload)
- Each health check: ~50ms (psutil scans + /proc reads)
- No GPU memory impact — actors are CPU-only
- Log writes: ~1KB per healthy check, ~10KB per unhealthy detailed dump
- Network: one dict (~500 bytes) per node per round via Ray object store

### Error Handling

- **Actor creation failure**: logged, node skipped, retried next round
- **Actor health_check exception**: caught by driver, logged as error, node
  still tracked (not removed)
- **Actor unresponsive**: `ray.wait` timeout classifies it; driver logs
  warning but does not kill the actor (it may recover next round)
- **Dead node**: detected via `ray.nodes()`, actor killed and removed
- **psutil race conditions**: all process iteration wrapped in
  `try/except (NoSuchProcess, AccessDenied)` — processes can die between
  enumeration and inspection

### Stopping the Monitor

```bash
# Via Ray job management:
ray job stop <monitor_job_id>

# The driver catches KeyboardInterrupt and calls stop(),
# which ray.kill()s all detached actors.

# If the driver dies without cleanup, actors persist (detached lifetime).
# Next run reattaches to them automatically.
# To manually clean up orphaned actors:
python3 -c "
import ray; ray.init(address='auto')
for actor in ray.util.list_named_actors():
    if actor.startswith('health_'):
        ray.kill(ray.get_actor(actor))
        print(f'killed {actor}')
"
```
