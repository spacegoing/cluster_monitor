#!/usr/bin/env python3
"""Cluster health monitor. Run directly -- no -m or package install needed.

Usage:
    # One-shot check:
    python3 .../cluster_monitor/run.py --one-shot

    # Continuous monitoring (as Ray job):
    ray job submit --no-wait -- python3 .../cluster_monitor/run.py --interval 30

    # Custom thresholds:
    python3 .../cluster_monitor/run.py --thresholds '{"max_zombies": 5}'
"""

import sys
import os

# Add package parent to path so relative imports work when run as standalone script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json

import ray

from cluster_monitor.cluster_monitor import ClusterHealthMonitor
from cluster_monitor.health_report import AlertThresholds


def main():
    parser = argparse.ArgumentParser(
        description="Cluster-wide health monitor for zombie/thread detection")
    parser.add_argument("--interval", type=int, default=30,
                        help="Seconds between checks (default: 30)")
    parser.add_argument("--collect-timeout", type=int, default=20,
                        help="Timeout for collecting from nodes (default: 20)")
    parser.add_argument("--log-dir",
                        default="/root/myCodeLab/host/verl/logs/health_monitor",
                        help="Log directory on shared PFS")
    parser.add_argument("--one-shot", action="store_true",
                        help="Run once and exit")
    parser.add_argument("--thresholds", type=str, default=None,
                        help='JSON overrides, e.g. \'{"max_zombies": 5}\'')
    args = parser.parse_args()

    ray.init(address="auto")

    thresholds = AlertThresholds()
    if args.thresholds:
        overrides = json.loads(args.thresholds)
        thresholds = AlertThresholds(**overrides)

    monitor = ClusterHealthMonitor(
        interval=args.interval,
        collect_timeout=args.collect_timeout,
        thresholds=thresholds,
        log_dir=args.log_dir,
    )

    if args.one_shot:
        monitor.deploy_monitors()
        monitor.collect_and_report()
        monitor.stop()
    else:
        monitor.run()


if __name__ == "__main__":
    main()
