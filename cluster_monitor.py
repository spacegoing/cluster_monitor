"""Cluster-wide health monitor coordinator.

Discovers all alive nodes via ray.nodes(), deploys one NodeHealthMonitor actor
per node, and periodically collects health reports.
"""

import dataclasses
import logging
import os
import time
from datetime import datetime

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from .health_report import AlertThresholds, HealthReport
from .node_monitor import NodeHealthMonitor


class ClusterHealthMonitor:
    def __init__(
        self,
        interval: int = 30,
        collect_timeout: int = 20,
        thresholds: AlertThresholds | None = None,
        log_dir: str = "/root/myCodeLab/host/verl/logs/health_monitor",
    ):
        self.interval = interval
        self.collect_timeout = collect_timeout
        self.thresholds = thresholds or AlertThresholds()
        self.log_dir = log_dir
        self.monitors: dict[str, ray.actor.ActorHandle] = {}  # node_id -> actor
        self._node_ip_map: dict[str, str] = {}  # node_id -> ip (from ray.nodes)
        self._setup_central_logger(log_dir)

    def _setup_central_logger(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self.logger = logging.getLogger("health.cluster")
        self.logger.setLevel(logging.DEBUG)
        if not self.logger.handlers:
            fh = logging.FileHandler(f"{log_dir}/cluster.log")
            fh.setFormatter(logging.Formatter(
                "[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
            self.logger.addHandler(fh)
            # Also log to stdout so `ray job logs` works
            sh = logging.StreamHandler()
            sh.setFormatter(logging.Formatter(
                "[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
            sh.setLevel(logging.INFO)
            self.logger.addHandler(sh)
        self.logger.propagate = False

    def deploy_monitors(self):
        """Discover alive nodes via ray.nodes() and deploy one actor per node."""
        nodes = [n for n in ray.nodes()
                 if n["Alive"] and n["Resources"].get("CPU", 0) > 0]

        thresholds_dict = dataclasses.asdict(self.thresholds)
        alive_ids = set()

        for node in nodes:
            nid = node["NodeID"]
            alive_ids.add(nid)
            self._node_ip_map[nid] = node.get("NodeManagerAddress", "?")

            if nid in self.monitors:
                continue

            actor_name = f"health_{nid[:12]}"
            try:
                # Try to get existing actor (e.g., from a previous run)
                self.monitors[nid] = ray.get_actor(actor_name)
                self.logger.debug(f"Reattached to existing actor {actor_name}")
            except ValueError:
                self.monitors[nid] = NodeHealthMonitor.options(
                    name=actor_name,
                    lifetime="detached",
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id=nid, soft=False),
                ).remote(nid, thresholds_dict, self.log_dir)
                self.logger.debug(f"Deployed monitor on node {nid[:12]} "
                                  f"({self._node_ip_map[nid]})")

        # Remove monitors for dead nodes
        dead_ids = set(self.monitors.keys()) - alive_ids
        for nid in dead_ids:
            self.logger.warning(f"Node {nid[:12]} no longer alive, removing monitor")
            try:
                ray.kill(self.monitors[nid])
            except Exception:
                pass
            del self.monitors[nid]

        self.logger.info(f"Monitors deployed: {len(self.monitors)} nodes")

    def collect_and_report(self):
        """Collect health reports from all nodes, print summary."""
        if not self.monitors:
            self.logger.warning("No monitors deployed")
            return

        # Launch all health checks in parallel
        futures_to_nid = {}
        for nid, actor in self.monitors.items():
            ref = actor.health_check.remote()
            futures_to_nid[ref] = nid

        ready, not_ready = ray.wait(
            list(futures_to_nid.keys()),
            num_returns=len(futures_to_nid),
            timeout=self.collect_timeout,
        )

        # Process results
        reports: list[HealthReport] = []
        alert_reports: list[HealthReport] = []
        unresponsive_nids: list[str] = []

        for ref in ready:
            try:
                d = ray.get(ref)
                report = HealthReport(**d)
                reports.append(report)
                if not report.is_healthy:
                    alert_reports.append(report)
            except Exception as e:
                nid = futures_to_nid[ref]
                self.logger.error(f"Error getting report from {nid[:12]}: {e}")

        for ref in not_ready:
            nid = futures_to_nid[ref]
            unresponsive_nids.append(nid)

        # Format output
        now = datetime.now().strftime("%H:%M:%S")
        total = len(self.monitors)
        responded = len(reports)
        n_alerts = len(alert_reports)
        n_unresponsive = len(unresponsive_nids)

        if n_alerts == 0 and n_unresponsive == 0:
            summary = f"[{now}] CLUSTER HEALTH | {responded}/{total} nodes | all healthy"
            self.logger.info(summary)
        else:
            parts = []
            if n_alerts:
                parts.append(f"{n_alerts} ALERT")
            if n_unresponsive:
                parts.append(f"{n_unresponsive} UNRESPONSIVE")
            summary = (f"[{now}] CLUSTER HEALTH | {responded}/{total} nodes | "
                       + ", ".join(parts))
            self.logger.warning(summary)

            for report in alert_reports:
                self.logger.warning(f"  {report.one_line_summary()}")
                if report.detail:
                    log_path = f"{self.log_dir}/node_{report.hostname}.log"
                    self.logger.warning(f"  -> Detail in {log_path}")

            for nid in unresponsive_nids:
                ip = self._node_ip_map.get(nid, "?")
                self.logger.warning(
                    f"  [UNRESPONSIVE] node_id={nid[:12]}... ip={ip} "
                    f"(no response in {self.collect_timeout}s)")

    def stop(self):
        """Kill all monitor actors."""
        for nid, actor in self.monitors.items():
            try:
                ray.kill(actor)
            except Exception:
                pass
        self.monitors.clear()
        self.logger.info("All monitors stopped")

    def run(self):
        """Continuous monitoring loop. Ctrl-C or `ray job stop` to halt."""
        self.logger.info(
            f"Starting cluster health monitor (interval={self.interval}s, "
            f"timeout={self.collect_timeout}s)")
        self.deploy_monitors()
        try:
            while True:
                self.collect_and_report()
                self.deploy_monitors()  # pick up new nodes, remove dead
                time.sleep(self.interval)
        except KeyboardInterrupt:
            self.logger.info("Interrupted, stopping monitors...")
            self.stop()
