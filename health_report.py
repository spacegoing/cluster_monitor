"""Data structures for health monitoring — no external dependencies."""

from dataclasses import dataclass, field


@dataclass
class AlertThresholds:
    max_zombies: int = 10
    max_threads_per_proc: int = 200
    max_do_wait_threads: int = 10
    max_forked_children: int = 20
    max_total_fds: int = 50000


@dataclass
class HealthReport:
    hostname: str
    node_id: str
    ip: str
    timestamp: str
    zombie_count: int = 0
    total_python_threads: int = 0
    max_threads_pid: int = 0
    max_threads_count: int = 0
    do_wait_count: int = 0
    forked_children_count: int = 0
    total_fd_count: int = 0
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
            f"fds={self.total_fd_count:<6}"
            f"{' | ' + alert_str if alert_str else ''}"
        )
