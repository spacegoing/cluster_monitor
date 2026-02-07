"""Data structures for health monitoring — no external dependencies."""

from dataclasses import dataclass, field


@dataclass
class AlertThresholds:
    """Alert thresholds for cluster health monitoring.

    Derived from training config (run_fapo_combo.sh / lf.sh):
      - 4 FAPO jobs x 16 nodes = 64 nodes total, 128 GPUs each job
      - Per node: 1 RewardLoopWorker (max_concurrency=1000)
      - ThreadPoolExecutor: min(32, cpu_count+4) ~ 32-36 threads
      - n_resp_per_prompt=16, train_prompt_bsz=128 -> 2048 scoring calls/step
      - 16 nodes/job -> 128 calls/node/step, capped by TPE at ~32 concurrent
      - Per nemogym_code call: 1 daemon thread + 1 Manager process + 1 subprocess

    Domain risk (from codegen_zombie_analysis/analysis.md):
      nemogym_code:       CRITICAL - multiprocessing.Process + Manager (555s raw join)
      unscrambling:       MEDIUM   - thread-only, 26.5% timeout rate
      nemogym_workplace:  LOW      - pure python, <0.001s, 0% timeout
      nemogym_math:       LOW      - pure python, 0.007s, 0% timeout
      nemogym_structured: NONE     - pure python, 0.005s, 0% timeout
      nemogym_mcqa:       NONE     - pure python, 0.004s, 0% timeout
      nemogym_if:         NONE     - pure python, 0.011s, 0% timeout
      typos:              NONE     - pure python, 0.007s, 0% timeout
      connections:        NONE     - pure python, 0.068s, 0% timeout
    """
    max_zombies: int = 10           # With timeout fix applied, should be ~0; >10 = fix broken
    max_threads_per_proc: int = 200 # Normal RewardLoopWorker peak: ~100 (main + 32 TPE + 32 daemon)
    max_do_wait_threads: int = 10   # Threads stuck in p.join(); with fix, clears within 30s
    max_forked_children: int = 50   # Normal peak: ~64 (32 Manager + 32 subprocess); 50 = early warning
    max_total_fds: int = 50000      # System-wide FD total across all processes


@dataclass
class HealthReport:
    hostname: str
    node_id: str
    ip: str
    timestamp: str
    # all-process metrics (system-wide, not filtered)
    zombie_count: int = 0           # all zombie processes, any type
    total_procs: int = 0            # system-wide process count
    total_threads: int = 0          # system-wide thread count across all procs
    total_fd_count: int = 0         # system-wide FD count across all procs
    # python-specific metrics (zombie bug lives in python processes)
    total_python_procs: int = 0     # python process count
    total_python_threads: int = 0   # threads across all python processes
    max_threads_pid: int = 0        # PID of python proc with most threads
    max_threads_count: int = 0      # thread count in that proc
    do_wait_count: int = 0          # python threads in do_wait (p.join)
    forked_children_count: int = 0  # python-parented-by-python (Manager + subprocess)
    # verdict
    is_healthy: bool = True
    alerts: list[str] = field(default_factory=list)
    detail: str = ""

    def one_line_summary(self) -> str:
        status = " OK " if self.is_healthy else "ALRT"
        alert_str = "; ".join(self.alerts) if self.alerts else ""
        return (
            f"[{status}] {self.hostname:<20} {self.ip:<16} | "
            f"zombie={self.zombie_count:<3} thr={self.total_python_threads:<5} "
            f"max_thr={self.max_threads_count:<4}(pid={self.max_threads_pid}) "
            f"do_wait={self.do_wait_count:<3} forked={self.forked_children_count:<3} "
            f"fds={self.total_fd_count:<6} "
            f"procs={self.total_procs:<4} sys_thr={self.total_threads:<5}"
            f"{' | ' + alert_str if alert_str else ''}"
        )
