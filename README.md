# Cluster-Wide Health Monitor

Detects zombie subprocess accumulation, thread leaks, and file descriptor
exhaustion across all training nodes. Runs as a separate Ray job alongside
training — one lightweight actor per node, coordinated by a single driver.

Built to catch the freeze bug where `nemogym_code` scoring spawns
`multiprocessing.Process` subprocesses with a 555s join timeout vs 45s parent
timeout, accumulating zombies and stuck `do_wait` threads until the node hangs.
See `codegen_zombie_analysis/analysis.md` for the full root cause analysis.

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
# 1. Start training jobs (4 FAPO combos, 16 nodes each, 64 total)
./lf.sh 30 31 60 61

# 2. Start monitor (separate Ray job, covers all 64 nodes)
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
| `--log-dir` | `/root/myCodeLab/host/verl/logs/health_monitor` | Log directory (on shared PFS) |
| `--one-shot` | off | Run one check round and exit |
| `--thresholds` | (defaults) | JSON string to override alert thresholds |

### Threshold Overrides

```bash
# Show defaults (derived from training config, see section 2.3):
#   max_zombies=10, max_threads_per_proc=200, max_do_wait_threads=10,
#   max_forked_children=50, max_total_fds=50000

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
  [ALRT] gpu-node-07         6.193.120.66     | zombie=23  thr=312   max_thr=247 (pid=13517) do_wait=18  forked=35   fds=2104   procs=287  sys_thr=1420  | ZOMBIES=23; 18 THREADS IN do_wait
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
(process classification, process tree, thread detail, zombie list, forked
children, FD counts, wchan summary) that only get generated when a node
is unhealthy.


## 2. Design Manual

### 2.1 Package Layout

```
cluster_monitor/
  __init__.py           Exports: AlertThresholds, HealthReport, ClusterHealthMonitor
  run.py                Standalone entry point (python3 .../run.py, no -m needed)
  health_report.py      AlertThresholds + HealthReport dataclasses
  health_metrics.py     Per-node metric collection (psutil + /proc)
  node_monitor.py       @ray.remote NodeHealthMonitor actor
  cluster_monitor.py    ClusterHealthMonitor coordinator class
```

### 2.2 Domain Awareness

The monitor tracks all 9 scoring domains from the NemoGym reward blend.
Only `nemogym_code` spawns subprocesses — it is the sole source of the
zombie accumulation bug. Other domains run as pure-python computation
inside threads and cannot leak child processes or FDs.

| Domain | Avg Elapsed | Timeout Rate | Spawns Subprocess? | Hang Risk |
|--------|------------|-------------|-------------------|-----------|
| **nemogym_code** | **1.2s** | **0.9%** | **YES** (mp.Process + Manager) | **CRITICAL** |
| **unscrambling** | **4.0s** | **26.5%** | No | MEDIUM (thread leak) |
| nemogym_workplace | 0.00006s | 0% | No | LOW |
| nemogym_math | 0.007s | 0% | No | LOW |
| nemogym_structured | 0.005s | 0% | No | NONE |
| nemogym_mcqa | 0.004s | 0% | No | NONE |
| nemogym_if | 0.011s | 0% | No | NONE |
| typos | 0.007s | 0% | No | NONE |
| connections | 0.068s | 0% | No | NONE |

**What each domain creates per call** (inside RewardLoopWorker process):

- `nemogym_code`: 1 TPE thread + 1 daemon thread + 1 Manager server process
  + 1 code execution subprocess + 2 FDs (Manager socket pair)
- `unscrambling`: 1 TPE thread + 1 daemon thread (no subprocess)
- All others: 1 TPE thread + 1 daemon thread (daemon exits almost immediately)

The monitor detects accumulation via:
- `zombie_count` — unreaped code_gen subprocesses
- `forked_children_count` — live Manager servers + code execution subprocesses
- `do_wait_count` — threads stuck in `p.join()` (specific to nemogym_code)
- `max_threads_count` — abandoned daemon threads (nemogym_code + unscrambling)

Process classification (`classify_process()`) tags each process as one of:
`raylet`, `gcs`, `vllm`, `reward_worker`, `agent_worker`, `verl_trainer`,
`python_other`, `non_python`. This appears in the detailed dump to help
identify which component is leaking.

### 2.3 Threshold Derivation from Training Config

Thresholds are derived from `run_fapo_combo.sh` and `lf.sh`:

```
Config values:
  NNODES=16 per job                    (run_fapo_combo.sh:72)
  4 jobs from lf.sh                    (lf.sh:30)  -> 64 total nodes
  n_resp_per_prompt=16                 (run_fapo_combo.sh:67)
  train_prompt_bsz=128                 (run_fapo_combo.sh:66)
  reward_model.reward_manager=dapo     (run_fapo_combo.sh:347)
  max_concurrency=1000                 (reward_loop.py:111)
  ThreadPoolExecutor: min(32, cpu+4)   -> ~32-36 threads per RewardLoopWorker

Per step:
  128 prompts x 16 responses = 2048 scoring calls total
  16 nodes/job -> 128 calls/node/step
  TPE caps at ~32 concurrent calls
```

| Threshold | Default | Derivation |
|-----------|---------|------------|
| `max_zombies` | `10` | With timeout fix, zombies should be ~0. Fix sets `join_timeout = min(555, parent_timeout - 15)` = 30s, so cleanup always runs before Layer 1 abandons the thread. >10 zombies means the fix is broken or not deployed. |
| `max_threads_per_proc` | `200` | Normal RewardLoopWorker peak: ~100 threads (1 main + 32 TPE + 32 daemon + asyncio + overhead). 200 means ~100 accumulated abandoned daemon threads from timed-out scoring calls. |
| `max_do_wait_threads` | `10` | `do_wait` = thread blocked in `waitpid()` via `p.join()`. With fix, `p.join(timeout=30)` returns within 30s. >10 threads in `do_wait` means many code_gen calls are hitting the join timeout simultaneously. |
| `max_forked_children` | `50` | Normal peak with 32 TPE threads all on nemogym_code: ~64 (32 Manager servers + 32 subprocesses). Set to 50 for early warning before hitting the full 64 peak. In practice, blend ratio means ~5-10 concurrent code_gen calls, so normal is ~10-20. |
| `max_total_fds` | `50000` | System-wide FD count across all processes on the node. Per Manager: 2 FDs (socket pair). Per code_gen subprocess: ~5 FDs (stdin/stdout/stderr + inherited). Normal: ~500 FDs per RewardLoopWorker. 50K means catastrophic FD leak. |

### 2.4 Architecture: Driver + Per-Node Actors

```
Driver process (ClusterHealthMonitor)          <- runs wherever Ray schedules it
  |
  |  ray.nodes() -> discover all 64 alive nodes
  |  Deploy one NodeHealthMonitor actor per node
  |
  |  Every <interval> seconds:
  |    actor.health_check.remote() for all actors
  |    ray.wait(futures, timeout=<collect_timeout>)
  |    Print summary to stdout + cluster.log
  |    Re-discover nodes (pick up new, drop dead)
  |
  ├── NodeHealthMonitor @ pod-1   (Ray actor, num_cpus=0.1, pinned)
  ├── NodeHealthMonitor @ pod-2
  ├── ...
  └── NodeHealthMonitor @ pod-64
```

The monitor is job-agnostic. It uses `ray.nodes()` to discover ALL alive nodes
in the Ray cluster. If you run 4 training jobs on 64 nodes, the monitor covers
all 64 automatically — no per-job configuration needed.

### 2.5 Dependency Graph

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

### 2.6 How `run.py` Works Without `-m`

`run.py` manipulates `sys.path` at the top:

```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

This adds `thread_safe_timeout/` (the parent of `cluster_monitor/`) to the
Python path. After that, `from cluster_monitor.cluster_monitor import ...`
resolves as an absolute import. No `__init__.py` needed in parent directories,
no `pip install`, no `-m` flag.

### 2.7 Actor Deployment Details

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

### 2.8 Data Flow Per Health Check Round

```
1. Driver calls actor.health_check.remote() on all N actors (parallel)
2. ray.wait(futures, timeout=collect_timeout) — collects results
3. For each responding actor:
   a. Actor runs collect_node_health():
      SYSTEM-WIDE (all process types):
      - get_system_stats()             -> total procs, threads, FDs, by_class
      - count_zombies()                -> ALL zombie processes (any type)
      PYTHON-SPECIFIC (zombie bug vector):
      - count_forked_python_children() -> Manager servers + code_gen subprocesses
      - get_python_thread_stats()      -> total threads, max-thread process
      - count_do_wait_threads()        -> ALL threads in do_wait (any process)
   b. Evaluate against AlertThresholds -> set is_healthy, populate alerts[]
   c. If unhealthy: generate_detailed_report() -> 7-section diagnostic dump
   d. Log to per-node file (node_{hostname}.log)
   e. Return HealthReport as dict (dataclasses.asdict for Ray serialization)
4. Driver classifies responses: healthy / alert / unresponsive
5. Driver prints summary to stdout and writes to cluster.log
6. For alert nodes: log pointer to per-node detail file
```

### 2.9 What Each Metric Catches

| Metric | Scope | Threshold | What It Detects |
|--------|-------|-----------|-----------------|
| `zombie_count` | all procs | `max_zombies=10` | Unreaped subprocesses (code_gen killed but parent didn't `wait()`) |
| `max_threads_count` | python | `max_threads_per_proc=200` | Abandoned daemon threads from `_run_score_with_timeout` (nemogym_code + unscrambling) |
| `do_wait_count` | all procs | `max_do_wait_threads=10` | Threads stuck in `p.join()` waiting for subprocess (nemogym_code only) |
| `forked_children_count` | py->py | `max_forked_children=50` | Live Manager servers + code execution subprocesses (nemogym_code only) |
| `total_fd_count` | all procs | `max_total_fds=50000` | FD exhaustion from leaked pipes/sockets (Manager IPC, subprocess stdio) |
| `total_procs` | all procs | (info) | System-wide process count — trend indicator |
| `total_threads` | all procs | (info) | System-wide thread count — trend indicator |
| `total_python_procs` | python | (info) | Python process count — should be stable across steps |

### 2.10 Detailed Report Sections

When a node is unhealthy, `generate_detailed_report()` produces a 7-section
diagnostic dump:

1. **System summary** — system-wide process/thread/FD totals, classification
   by role (raylet, gcs, vllm, reward_worker, agent_worker, verl_trainer,
   python_other, non_python), python breakdown, FD limits.
2. **Process tree** — htop-style tree rooted at ray/verl processes.
   Shows PID, thread count, RSS, FD count, zombie flags.
3. **Per-thread detail** — every thread for **any** process with >20 threads
   (not just python). Includes TID, thread name, state, wchan, age, CPU time,
   process class tag. Marks stuck threads (`do_wait` > 2min, `futex`/`poll`
   > 5min with 0 CPU).
4. **Zombies** — all zombie processes (any type) with PID, PPID, age, parent
   cmdline.
5. **Forked children** — python-parented-by-python processes (Manager servers,
   code_gen subprocesses from nemogym_code scoring).
6. **FD counts** — top 20 FD consumers across **all** process types (not just
   python), with python/non-python tag. System-wide FD limits.
7. **Wchan summary** — kernel wait channel histogram for all processes AND
   python-only breakdown, annotated (do_wait = p.join, futex = lock,
   ep_poll = asyncio, etc).

### 2.11 Relation to `diagnose_hang.py`

`health_metrics.py` is a refactored extraction of `diagnose_hang.py`. The key
differences:

| Aspect | `diagnose_hang.py` | `health_metrics.py` |
|--------|--------------------|---------------------|
| Output | Prints to stdout | Returns data structures/strings |
| Scope | Python processes only | All processes system-wide |
| Process tagging | None | `classify_process()` by role |
| FD scan | Python only | All processes |
| Thread scan | Python with >20 threads | Any process with >20 threads |
| Wchan | Python only | All + python breakdown |
| Usage | Manual one-shot | Programmatic inside Ray actors |

Shared helpers copied verbatim:

| Function | Purpose |
|----------|---------|
| `read_proc(path, default)` | Safe `/proc` file read |
| `get_thread_info(pid)` | Per-thread info from `/proc/[pid]/task/` |
| `fmt_duration(seconds)` | Format as "5m30s" |
| `count_fds(pid)` | Count from `/proc/[pid]/fd` |
| `is_python(proc)` | Check if process is python |
| `get_cmdline_str(proc, maxlen)` | Get truncated command line |

### 2.12 Node Discovery and Lifecycle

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

### 2.13 Resource Footprint

- 64 actors x 0.1 CPU = 6.4 CPUs total (negligible vs training workload)
- Each health check: ~100ms (psutil scans + /proc reads across all processes)
- No GPU memory impact — actors are CPU-only
- Log writes: ~1KB per healthy check, ~15KB per unhealthy detailed dump
- Network: one dict (~600 bytes) per node per round via Ray object store

### 2.14 Error Handling

- **Actor creation failure**: logged, node skipped, retried next round
- **Actor health_check exception**: caught by driver, logged as error, node
  still tracked (not removed)
- **Actor unresponsive**: `ray.wait` timeout classifies it; driver logs
  warning but does not kill the actor (it may recover next round)
- **Dead node**: detected via `ray.nodes()`, actor killed and removed
- **psutil race conditions**: all process iteration wrapped in
  `try/except (NoSuchProcess, AccessDenied)` — processes can die between
  enumeration and inspection

### 2.15 Stopping the Monitor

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
