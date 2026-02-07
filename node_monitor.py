"""Per-node Ray actor that collects health metrics."""

import dataclasses
import logging
import os
import socket

import ray

from .health_metrics import collect_node_health, generate_detailed_report
from .health_report import AlertThresholds


@ray.remote(num_cpus=0.1)
class NodeHealthMonitor:
    def __init__(self, node_id: str, thresholds_dict: dict, log_dir: str):
        self.node_id = node_id
        self.thresholds = AlertThresholds(**thresholds_dict)
        self.hostname = socket.gethostname()
        self._setup_logger(log_dir)

    def _setup_logger(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self.logger = logging.getLogger(f"health.{self.hostname}")
        self.logger.setLevel(logging.DEBUG)
        # Avoid duplicate handlers on actor restart
        if not self.logger.handlers:
            fh = logging.FileHandler(f"{log_dir}/node_{self.hostname}.log")
            fh.setFormatter(logging.Formatter(
                "[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
            self.logger.addHandler(fh)
        self.logger.propagate = False

    def health_check(self) -> dict:
        """Run health check and return report as dict (for Ray serialization)."""
        report = collect_node_health(self.node_id, self.thresholds)
        level = logging.WARNING if not report.is_healthy else logging.DEBUG
        self.logger.log(level, report.one_line_summary())
        if not report.is_healthy:
            report.detail = generate_detailed_report()
            self.logger.warning(f"DETAILED REPORT:\n{report.detail}")
        return dataclasses.asdict(report)
