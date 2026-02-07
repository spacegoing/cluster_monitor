"""Per-node metric collection. Runs inside each NodeHealthMonitor actor.

Core logic refactored from diagnose_hang.py — returns data instead of printing.
Depends only on psutil + /proc (Linux, available in all training pods).

Tracks ALL processes and threads system-wide. Python-specific metrics are
kept separate because the zombie bug lives in RewardLoopWorker (python).

Domain coverage (from codegen_zombie_analysis/analysis.md):
  nemogym_code:       CRITICAL - multiprocessing.Process + Manager (555s raw join)
  unscrambling:       MEDIUM   - thread-only, 26.5% timeout rate
  nemogym_workplace:  LOW      nemogym_math: LOW
  nemogym_structured: NONE     nemogym_mcqa: NONE    nemogym_if: NONE
  typos:              NONE     connections:  NONE
Only nemogym_code spawns subprocesses. All others are pure-python scoring.
"""

import os
import socket
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import psutil

from .health_report import AlertThresholds, HealthReport

# ── Helpers (from diagnose_hang.py) ──────────────────────────────────────


def read_proc(path: str, default: str = "") -> str:
    try:
        return Path(path).read_text().strip()
    except (OSError, PermissionError):
        return default


def get_thread_info(pid: int) -> list[dict]:
    """Read per-thread info from /proc/[pid]/task/[tid]/."""
    threads = []
    task_dir = f"/proc/{pid}/task"
    if not os.path.isdir(task_dir):
        return threads

    boot_time = psutil.boot_time()
    hz = os.sysconf("SC_CLK_TCK")
    now = time.time()

    for tid_str in sorted(os.listdir(task_dir), key=lambda x: int(x)):
        tid = int(tid_str)
        base = f"{task_dir}/{tid}"
        if not os.path.isdir(base):
            continue

        name = read_proc(f"{base}/comm", "?")
        stat_raw = read_proc(f"{base}/stat")
        if not stat_raw:
            threads.append({"tid": tid, "name": name, "state": "?",
                            "wchan": "?", "age_s": 0, "cpu_s": 0.0})
            continue

        i = stat_raw.rfind(")")
        fields = stat_raw[i + 2:].split()
        state = fields[0] if len(fields) > 0 else "?"
        utime = int(fields[11]) if len(fields) > 12 else 0
        stime = int(fields[12]) if len(fields) > 13 else 0
        starttime = int(fields[19]) if len(fields) > 20 else 0

        cpu_s = (utime + stime) / hz
        age_s = now - (boot_time + starttime / hz) if starttime else 0

        wchan = read_proc(f"{base}/wchan", "?")
        if wchan == "0":
            wchan = "[running]"

        threads.append({
            "tid": tid, "name": name, "state": state,
            "wchan": wchan, "age_s": age_s, "cpu_s": cpu_s,
        })
    return threads


def fmt_duration(seconds: float) -> str:
    if seconds < 0:
        return "?"
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}h{s % 3600 // 60}m"
    if s >= 60:
        return f"{s // 60}m{s % 60}s"
    return f"{s}s"


def count_fds(pid: int) -> int:
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except (OSError, PermissionError):
        return -1


def is_python(proc: psutil.Process) -> bool:
    try:
        return "python" in proc.name().lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def get_cmdline_str(proc: psutil.Process, maxlen: int = 120) -> str:
    try:
        cmd = " ".join(proc.cmdline())
        return cmd[:maxlen] if len(cmd) > maxlen else cmd
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return "?"


def classify_process(proc: psutil.Process) -> str:
    """Classify a process by role. Returns one of:
    raylet, gcs, vllm, reward_worker, agent_worker, verl_trainer,
    manager_server, python_other, non_python.
    """
    try:
        name = proc.name()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return "non_python"
    name_lower = name.lower()

    if "raylet" in name_lower:
        return "raylet"
    if "gcs_server" in name_lower:
        return "gcs"

    if "python" not in name_lower:
        return "non_python"

    cmd = get_cmdline_str(proc, 300)
    if "verl.trainer.main_ppo" in cmd or "main_ppo" in cmd:
        return "verl_trainer"
    if "vllm" in cmd or "vllm_async_server" in cmd:
        return "vllm"
    if "RewardLoopWorker" in cmd or "reward_loop" in cmd:
        return "reward_worker"
    if "AgentLoopWorker" in cmd or "agent_loop" in cmd:
        return "agent_worker"
    # Manager server processes are forked from RewardLoopWorker;
    # they keep the parent's cmdline but have very few threads (1-2)
    # and are children of a python process. Detected by forked_children scan.
    return "python_other"


# ── Metric collection functions ──────────────────────────────────────────
# System-wide metrics scan ALL processes. Python-specific metrics use
# is_python() filter because the zombie bug lives there.


def get_system_stats() -> dict:
    """System-wide process, thread, and FD counts (all types, not just python).

    Returns: {total_procs, total_threads, total_fds, by_class: {class: count}}
    """
    total_procs = 0
    total_threads = 0
    total_fds = 0
    by_class = Counter()

    for proc in psutil.process_iter(["pid", "name", "num_threads"]):
        try:
            total_procs += 1
            total_threads += proc.info.get("num_threads") or 0
            fds = count_fds(proc.pid)
            if fds > 0:
                total_fds += fds
            by_class[classify_process(proc)] += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    return {
        "total_procs": total_procs,
        "total_threads": total_threads,
        "total_fds": total_fds,
        "by_class": dict(by_class),
    }


def count_zombies() -> tuple[int, list[dict]]:
    """Return (count, list of zombie info dicts). Scans ALL processes."""
    zombies = []
    for proc in psutil.process_iter(["pid", "ppid", "name", "status",
                                      "create_time"]):
        try:
            if proc.info["status"] == "zombie":
                age = time.time() - proc.info["create_time"]
                parent_cmd = "?"
                try:
                    parent = psutil.Process(proc.info["ppid"])
                    parent_cmd = get_cmdline_str(parent, 60)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                zombies.append({
                    "pid": proc.info["pid"],
                    "ppid": proc.info["ppid"],
                    "name": proc.info["name"],
                    "age": age,
                    "parent_cmd": parent_cmd,
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return len(zombies), zombies


def count_forked_python_children() -> tuple[int, list[dict]]:
    """Return (count, list of forked child info dicts).

    Counts python processes whose parent is also python. These are:
    - multiprocessing.Manager server processes (nemogym_code scoring)
    - multiprocessing.Process code execution subprocesses (_temp_run)
    - Any other python-forked children

    With 32 TPE threads all on nemogym_code, normal peak is ~64
    (32 Manager + 32 subprocess). Threshold 50 gives early warning.
    """
    forked = []
    for proc in psutil.process_iter(["pid", "ppid", "name", "status",
                                      "create_time"]):
        if not is_python(proc):
            continue
        try:
            ppid = proc.info["ppid"]
            parent = psutil.Process(ppid)
            if not is_python(parent):
                continue
            age = time.time() - proc.info["create_time"]
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            forked.append({
                "pid": proc.pid,
                "ppid": ppid,
                "status": proc.info["status"],
                "age": age,
                "rss_mb": rss_mb,
                "cmd": get_cmdline_str(proc, 70),
                "parent_cmd": get_cmdline_str(parent, 50),
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return len(forked), forked


def get_python_thread_stats() -> dict:
    """Return {total, max_pid, max_count, proc_count}."""
    total = 0
    max_pid = 0
    max_count = 0
    proc_count = 0
    for proc in psutil.process_iter(["pid", "name", "num_threads"]):
        if not is_python(proc):
            continue
        try:
            nt = proc.num_threads()
            total += nt
            proc_count += 1
            if nt > max_count:
                max_count = nt
                max_pid = proc.pid
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return {"total": total, "max_pid": max_pid, "max_count": max_count,
            "proc_count": proc_count}


def count_do_wait_threads() -> int:
    """Count threads with wchan=do_wait (stuck in p.join()).

    Scans ALL processes, not just python. Manager server processes and
    code execution subprocesses can also have threads in do_wait.
    """
    count = 0
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            for t in get_thread_info(proc.pid):
                if t["wchan"] == "do_wait":
                    count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return count


def collect_node_health(node_id: str, thresholds: AlertThresholds) -> HealthReport:
    """Collect all metrics (system-wide + python-specific) and evaluate."""
    hostname = socket.gethostname()
    ip = _get_node_ip()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # System-wide metrics (all process types)
    sys_stats = get_system_stats()
    zombie_count, _ = count_zombies()

    # Python-specific metrics (zombie bug vector)
    forked_count, _ = count_forked_python_children()
    py_stats = get_python_thread_stats()
    do_wait = count_do_wait_threads()

    alerts = []
    if zombie_count > thresholds.max_zombies:
        alerts.append(f"ZOMBIES={zombie_count}")
    if py_stats["max_count"] > thresholds.max_threads_per_proc:
        alerts.append(f"HIGH THREAD COUNT={py_stats['max_count']}(pid={py_stats['max_pid']})")
    if do_wait > thresholds.max_do_wait_threads:
        alerts.append(f"{do_wait} THREADS IN do_wait")
    if forked_count > thresholds.max_forked_children:
        alerts.append(f"FORKED CHILDREN={forked_count}")
    if sys_stats["total_fds"] > thresholds.max_total_fds:
        alerts.append(f"HIGH FDs={sys_stats['total_fds']}")

    return HealthReport(
        hostname=hostname,
        node_id=node_id,
        ip=ip,
        timestamp=timestamp,
        # system-wide
        zombie_count=zombie_count,
        total_procs=sys_stats["total_procs"],
        total_threads=sys_stats["total_threads"],
        total_fd_count=sys_stats["total_fds"],
        # python-specific
        total_python_procs=py_stats["proc_count"],
        total_python_threads=py_stats["total"],
        max_threads_pid=py_stats["max_pid"],
        max_threads_count=py_stats["max_count"],
        do_wait_count=do_wait,
        forked_children_count=forked_count,
        # verdict
        is_healthy=len(alerts) == 0,
        alerts=alerts,
    )


def _get_node_ip() -> str:
    """Best-effort IP address."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return socket.gethostbyname(socket.gethostname())


# ── Detailed report (for unhealthy nodes) ────────────────────────────────

SEP = "=" * 78
THIN = "-" * 78


def generate_detailed_report() -> str:
    """Full text dump — 7 sections covering all processes and threads."""
    lines = []
    _w = lines.append

    _w(f"{SEP}")
    _w(f"DETAILED HEALTH DUMP — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} — "
       f"{socket.gethostname()}")
    _w(SEP)

    _report_system_summary(lines)
    _report_process_tree(lines)
    _report_thread_detail(lines)
    _report_zombies(lines)
    _report_forked_children(lines)
    _report_fd_counts(lines)
    _report_wchan_summary(lines)

    return "\n".join(lines)


def _report_system_summary(lines: list[str]):
    """Section 1: System-wide process classification and totals."""
    _w = lines.append
    _w(f"\n{SEP}")
    _w("1. SYSTEM-WIDE PROCESS SUMMARY (all types)")
    _w(SEP)

    sys_stats = get_system_stats()
    _w(f"\n  Total processes:  {sys_stats['total_procs']}")
    _w(f"  Total threads:   {sys_stats['total_threads']}")
    _w(f"  Total FDs:       {sys_stats['total_fds']}")

    _w(f"\n  BY PROCESS CLASS:")
    for cls, count in sorted(sys_stats["by_class"].items(), key=lambda x: -x[1]):
        _w(f"    {cls:<20} {count:>5}")

    # Python-specific breakdown
    py_stats = get_python_thread_stats()
    _w(f"\n  PYTHON PROCESSES: {py_stats['proc_count']}")
    _w(f"    Total threads:   {py_stats['total']}")
    _w(f"    Max threads:     {py_stats['max_count']} (PID {py_stats['max_pid']})")

    zombie_count, _ = count_zombies()
    _w(f"\n  ZOMBIES (all types): {zombie_count}")

    forked_count, _ = count_forked_python_children()
    _w(f"  FORKED CHILDREN (py->py): {forked_count}")
    _w(f"    (Manager servers + code_gen subprocesses from nemogym_code scoring)")

    try:
        file_nr = read_proc("/proc/sys/fs/file-nr")
        if file_nr:
            parts = file_nr.split()
            _w(f"\n  FD LIMITS: {parts[0]} allocated / {parts[2]} max")
    except Exception:
        pass


def _report_process_tree(lines: list[str]):
    _w = lines.append
    _w(f"\n{SEP}")
    _w("2. PROCESS TREE (htop-style)")
    _w(SEP)

    all_procs = {}
    children_map = defaultdict(list)
    for proc in psutil.process_iter(["pid", "ppid", "name", "status"]):
        try:
            info = proc.info
            all_procs[info["pid"]] = proc
            children_map[info["ppid"]].append(info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    roots = set()
    for proc in all_procs.values():
        try:
            cmd = get_cmdline_str(proc, 200)
            if any(k in cmd for k in ["raylet", "verl.trainer", "ray::IDLE",
                                       "ray job", "gcs_server"]):
                roots.add(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    if not roots:
        _w("  (No ray/verl processes found on this node)")
        return

    def tree(pid, prefix="", is_last=True):
        proc = all_procs.get(pid)
        if proc is None:
            return
        try:
            name = proc.name()
            status = proc.status()
            n_threads = proc.num_threads()
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            fds = count_fds(pid)
            cmd = get_cmdline_str(proc, 80)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return

        connector = "└─" if is_last else "├─"
        flag = ""
        if status == "zombie":
            flag = " [ZOMBIE]"
        if n_threads > 100:
            flag += f" [!{n_threads} threads]"

        _w(f"{prefix}{connector} PID {pid:>7} | {n_threads:>4} thr | "
           f"{rss_mb:>7.0f} MB | {fds:>5} fds | {status:<8}{flag}")
        _w(f"{prefix}{'   ' if is_last else '│  '}   {cmd}")

        kids = children_map.get(pid, [])
        for i, child_pid in enumerate(kids):
            child_prefix = prefix + ("   " if is_last else "│  ")
            tree(child_pid, child_prefix, i == len(kids) - 1)

    for root_pid in sorted(roots):
        _w("")
        tree(root_pid)


def _report_thread_detail(lines: list[str]):
    """Per-thread detail for ALL processes with >20 threads (not just python)."""
    _w = lines.append
    _w(f"\n{SEP}")
    _w("3. PER-THREAD DETAIL (all processes with >20 threads)")
    _w(SEP)
    _w("")
    _w("Showing every thread for ANY process with >20 threads.")
    _w("Threads stuck in p.join() show wchan=do_wait; manager.shutdown()=futex/poll")
    _w("")

    found = False
    for proc in sorted(psutil.process_iter(["pid", "name", "num_threads"]),
                       key=lambda p: p.info.get("num_threads", 0), reverse=True):
        try:
            n_threads = proc.num_threads()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if n_threads <= 20:
            continue

        found = True
        pid = proc.pid
        cmd = get_cmdline_str(proc, 100)
        proc_class = classify_process(proc)
        try:
            rss_mb = proc.memory_info().rss / (1024 * 1024)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            rss_mb = 0
        fds = count_fds(pid)

        _w(f"┌─ PID {pid} | {n_threads} threads | {rss_mb:.0f} MB RSS | "
           f"{fds} FDs | class={proc_class}")
        _w(f"│  {cmd}")
        _w("│")
        _w(f"│  {'TID':>9}  {'THREAD_NAME':<29}  {'ST':>2}  "
           f"{'WCHAN':<24}  {'AGE':>8}  {'CPU':>8}")
        _w(f"│  {'─' * 9}  {'─' * 29}  {'─' * 2}  "
           f"{'─' * 24}  {'─' * 8}  {'─' * 8}")

        threads = get_thread_info(pid)
        wchan_counter = Counter()
        old_stuck = 0

        for t in threads:
            wchan_counter[t["wchan"]] += 1
            age_str = fmt_duration(t["age_s"])
            cpu_str = f"{t['cpu_s']:.1f}s"

            marker = ""
            if t["wchan"] == "do_wait" and t["age_s"] > 120:
                marker = "  <- STUCK in p.join()"
                old_stuck += 1
            elif t["wchan"] in ("futex", "poll_schedule_timeout") and \
                    t["age_s"] > 300 and t["cpu_s"] < 0.1:
                marker = "  <- ABANDONED?"
                old_stuck += 1

            _w(f"│  {t['tid']:>9}  {t['name']:<29}  {t['state']:>2}  "
               f"{t['wchan']:<24}  {age_str:>8}  {cpu_str:>8}{marker}")

        _w("│")
        _w(f"│  WCHAN SUMMARY: {dict(wchan_counter.most_common(8))}")
        if old_stuck:
            _w(f"│  WARNING: {old_stuck} threads appear stuck (old, zero CPU, in do_wait/futex)")
        _w(f"└{'─' * 77}")
        _w("")

    if not found:
        _w("  (No processes with >20 threads found)")


def _report_zombies(lines: list[str]):
    """All zombie processes, any type."""
    _w = lines.append
    _w(f"\n{SEP}")
    _w("4. ZOMBIE PROCESSES (all types)")
    _w(SEP)

    zombie_count, zombies = count_zombies()
    _w(f"\nTotal zombies: {zombie_count}")
    if zombies:
        _w(f"\n  {'PID':>7}  {'PPID':>7}  {'AGE':>8}  {'NAME':<15}  PARENT_CMD")
        for z in sorted(zombies, key=lambda x: -x["age"])[:30]:
            _w(f"  {z['pid']:>7}  {z['ppid']:>7}  {fmt_duration(z['age']):>8}  "
               f"{z['name']:<15}  {z['parent_cmd']}")


def _report_forked_children(lines: list[str]):
    _w = lines.append
    _w(f"\n{SEP}")
    _w("5. FORKED PYTHON CHILDREN (python -> python)")
    _w(SEP)
    _w("\nThese are multiprocessing.Manager servers or code_gen subprocesses")
    _w("from nemogym_code scoring. Normal peak with 32 TPE threads: ~64.\n")

    forked_count, forked = count_forked_python_children()
    _w(f"Total forked python children: {forked_count}")
    if forked:
        for f in sorted(forked, key=lambda x: -x["age"])[:40]:
            flag = " [ZOMBIE]" if f["status"] == "zombie" else ""
            _w(f"\n  PID {f['pid']:>7}  <-  PPID {f['ppid']:>7}  |  "
               f"{f['status']:<8}{flag}  |  {fmt_duration(f['age']):>8}  |  "
               f"{f['rss_mb']:.0f} MB")
            _w(f"    parent: {f['parent_cmd']}")
            _w(f"    child:  {f['cmd']}")


def _report_fd_counts(lines: list[str]):
    """FD counts for ALL processes (not just python)."""
    _w = lines.append
    _w(f"\n{SEP}")
    _w("6. FILE DESCRIPTOR COUNTS (all processes)")
    _w(SEP)

    fd_info = []
    for proc in psutil.process_iter(["pid", "name", "num_threads"]):
        try:
            fds = count_fds(proc.pid)
            if fds < 0:
                continue
            fd_info.append({
                "pid": proc.pid,
                "fds": fds,
                "threads": proc.info.get("num_threads") or 0,
                "cmd": get_cmdline_str(proc, 70),
                "is_python": is_python(proc),
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    fd_info.sort(key=lambda x: -x["fds"])
    total_fds = sum(f["fds"] for f in fd_info)
    python_fds = sum(f["fds"] for f in fd_info if f["is_python"])

    _w(f"\n  Total FDs (all procs): {total_fds}")
    _w(f"  Total FDs (python):   {python_fds}")

    _w(f"\n  TOP 20 FD CONSUMERS:")
    _w(f"  {'FDs':>6}  {'PID':>7}  {'THR':>5}  {'TYPE':<4}  COMMAND")
    for f in fd_info[:20]:
        ptype = "py" if f["is_python"] else "sys"
        flag = " <- HIGH" if f["fds"] > 1000 else ""
        _w(f"  {f['fds']:>6}  {f['pid']:>7}  {f['threads']:>5}  "
           f"{ptype:<4}  {f['cmd']}{flag}")

    try:
        file_nr = read_proc("/proc/sys/fs/file-nr")
        if file_nr:
            parts = file_nr.split()
            _w(f"\n  System-wide: {parts[0]} allocated / {parts[2]} max")
    except Exception:
        pass


def _report_wchan_summary(lines: list[str]):
    """Wchan summary for ALL processes (not just python)."""
    _w = lines.append
    _w(f"\n{SEP}")
    _w("7. KERNEL WAIT CHANNEL SUMMARY (all processes)")
    _w(SEP)

    py_wchan = Counter()
    all_wchan = Counter()

    for proc in psutil.process_iter(["pid", "name"]):
        python = is_python(proc)
        try:
            for t in get_thread_info(proc.pid):
                all_wchan[t["wchan"]] += 1
                if python:
                    py_wchan[t["wchan"]] += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    _w(f"\n  ALL PROCESSES:")
    _w(f"  {'COUNT':>7}  WCHAN")
    for wchan, count in all_wchan.most_common(15):
        _w(f"  {count:>7}  {wchan}")

    _w(f"\n  PYTHON PROCESSES ONLY:")
    _w(f"  {'COUNT':>7}  WCHAN")
    for wchan, count in py_wchan.most_common(15):
        annotation = ""
        if wchan == "do_wait":
            annotation = "  <- waitpid(): threads in p.join() waiting for subprocess"
        elif wchan == "futex":
            annotation = "  <- lock/cond_var: could be manager.shutdown() or normal"
        elif wchan == "poll_schedule_timeout":
            annotation = "  <- poll/select: waiting on socket/pipe (Manager IPC)"
        elif wchan == "ep_poll":
            annotation = "  <- epoll_wait: asyncio event loop (normal)"
        elif wchan == "[running]":
            annotation = "  <- actively on CPU"
        _w(f"  {count:>7}  {wchan}{annotation}")
