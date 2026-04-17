"""
app/ingestion/mock_log_generator.py
------------------------------------
Generates realistic mock log streams for local development and testing.
Simulates several failure scenarios so the full analysis pipeline can be
exercised without a live Elasticsearch cluster.
"""

from __future__ import annotations

import random
import textwrap
from datetime import datetime, timedelta
from typing import Optional

from app.core.logging import get_logger
from app.models.schemas import MetricPoint

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

SCENARIOS = {
    "oom_kill": {
        "description": "Out-of-Memory kill / heap exhaustion",
        "log_template": textwrap.dedent("""\
            {ts} INFO  [payment-service] Starting request handler pool with 32 threads
            {ts} INFO  [payment-service] Connected to PostgreSQL at db-primary:5432
            {ts} INFO  [payment-service] Cache warming started (4.2 GB target)
            {ts} WARNING [payment-service] Heap usage at 78% (3.1 GB / 4.0 GB)
            {ts} WARNING [payment-service] Heap usage at 89% (3.6 GB / 4.0 GB)
            {ts} ERROR  [payment-service] GC overhead limit exceeded
            {ts} ERROR  [payment-service] java.lang.OutOfMemoryError: Java heap space
            {ts}     at java.util.Arrays.copyOf(Arrays.java:3236)
            {ts}     at java.util.ArrayList.grow(ArrayList.java:265)
            {ts}     at com.acme.payment.CacheLoader.loadAll(CacheLoader.java:142)
            {ts} CRITICAL [payment-service] Application killed by OOM killer (exit code 137)
            {ts} ERROR  [payment-service] Health check FAILED – service unreachable
            {ts} ERROR  [k8s-node-01] Container payment-service-7d9f4b (OOMKilled) restarted 3 times
        """),
    },
    "db_connection_pool": {
        "description": "Database connection pool exhaustion",
        "log_template": textwrap.dedent("""\
            {ts} INFO  [api-gateway] Request rate: 1240 req/s (normal)
            {ts} INFO  [user-service] DB pool size: 10/50 connections active
            {ts} INFO  [user-service] DB pool size: 32/50 connections active
            {ts} WARNING [user-service] DB pool size: 48/50 connections active
            {ts} ERROR  [user-service] Unable to acquire DB connection after 5000ms timeout
            {ts} ERROR  [user-service] com.zaxxer.hikari.pool.HikariPool: Connection is not available
            {ts} ERROR  [user-service] Retrying DB operation (attempt 1/3) for user_id=98123
            {ts} ERROR  [user-service] Retrying DB operation (attempt 2/3) for user_id=98123
            {ts} EXCEPTION [user-service] Max retry attempts exhausted
            {ts} ERROR  [user-service] SELECT query timeout after 30s on table=orders
            {ts} CRITICAL [user-service] 503 Service Unavailable – DB pool exhausted
            {ts} ERROR  [api-gateway] Upstream user-service returning 503 for /api/v2/users
            {ts} ERROR  [api-gateway] Circuit breaker OPEN for user-service after 5 consecutive failures
        """),
    },
    "disk_full": {
        "description": "Disk space exhaustion causing write failures",
        "log_template": textwrap.dedent("""\
            {ts} INFO  [data-pipeline] Kafka consumer lag: 1200 messages (acceptable)
            {ts} INFO  [data-pipeline] Writing batch 4801 to /data/warehouse/2024/05/
            {ts} WARNING [data-pipeline] Disk usage at 82% on /data (920 GB / 1.1 TB)
            {ts} WARNING [data-pipeline] Disk usage at 90% on /data
            {ts} ERROR  [data-pipeline] IOError: [Errno 28] No space left on device
            {ts} ERROR  [data-pipeline] Failed to write batch 4802 to /data/warehouse/2024/05/
            {ts} ERROR  [data-pipeline] Traceback (most recent call last):
            {ts}   File "pipeline.py", line 211, in flush_batch
            {ts}     f.write(serialized_data)
            {ts} OSError: [Errno 28] No space left on device
            {ts} CRITICAL [data-pipeline] Pipeline halted – cannot write output files
            {ts} ERROR  [monitoring] Alert: disk_free_bytes{host="data-node-03"} = 0
        """),
    },
    "cpu_spike": {
        "description": "Runaway CPU usage / infinite loop",
        "log_template": textwrap.dedent("""\
            {ts} INFO  [recommendation-engine] Starting daily model retraining job
            {ts} INFO  [recommendation-engine] Loaded 8.2M user events for training
            {ts} WARNING [recommendation-engine] CPU usage: 87% (worker-thread-14)
            {ts} WARNING [recommendation-engine] CPU usage: 97% (worker-thread-14) – threshold 90%
            {ts} ERROR  [recommendation-engine] Job exceeded CPU time limit (300s wall, 1200s CPU)
            {ts} ERROR  [recommendation-engine] Potential infinite loop in feature_extractor.py:338
            {ts} ERROR  [recommendation-engine] Thread dump:
            {ts}   "worker-thread-14" prio=5 tid=0x00007f cpu=97.3%
            {ts}     at com.acme.ml.FeatureExtractor.computeEmbedding(FeatureExtractor.py:338)
            {ts} CRITICAL [recommendation-engine] Training job KILLED after CPU limit breach
            {ts} ERROR  [scheduler] Job rec-engine-train-daily marked FAILED
        """),
    },
    "network_partition": {
        "description": "Network partition / split-brain in distributed cluster",
        "log_template": textwrap.dedent("""\
            {ts} INFO  [search-cluster] Cluster health: GREEN (3 nodes, 15 shards)
            {ts} WARNING [search-cluster] Node search-node-02 not responding to heartbeat
            {ts} ERROR  [search-cluster] Node search-node-02 removed from cluster (timeout)
            {ts} ERROR  [search-cluster] Shard reallocation triggered for primary shards [3,7,11]
            {ts} ERROR  [search-cluster] Cluster health: RED (2 nodes, 15 shards, 3 unassigned)
            {ts} CRITICAL [search-cluster] Split-brain detected: node search-node-02 believes it is primary
            {ts} ERROR  [api-gateway] Search requests returning 503 – cluster in RED state
            {ts} ERROR  [search-cluster] Cannot elect master: quorum not met (2/3 nodes visible)
            {ts} EXCEPTION [api-gateway] ReadTimeoutError reaching search-cluster after 10s
            {ts} CRITICAL [search-cluster] Data inconsistency risk: writes rejected until cluster recovers
        """),
    },
}


# ---------------------------------------------------------------------------
# Metric generators
# ---------------------------------------------------------------------------

def _generate_oom_metrics(base_ts: datetime) -> list[MetricPoint]:
    """Metrics matching the OOM scenario."""
    pts = []
    for i in range(12):
        ts = base_ts + timedelta(minutes=i * 5)
        heap = min(50 + i * 8, 98)  # rising heap
        pts.append(MetricPoint(name="jvm_heap_used_percent", value=heap, timestamp=ts, unit="%"))
        pts.append(MetricPoint(name="gc_pause_ms", value=20 + i * 40, timestamp=ts, unit="ms"))
    return pts


def _generate_db_pool_metrics(base_ts: datetime) -> list[MetricPoint]:
    pts = []
    for i in range(12):
        ts = base_ts + timedelta(minutes=i * 5)
        pool_pct = min(20 + i * 7, 100)
        pts.append(MetricPoint(name="db_pool_used_percent", value=pool_pct, timestamp=ts, unit="%"))
        pts.append(MetricPoint(name="db_query_latency_ms", value=50 + i * 120, timestamp=ts, unit="ms"))
    return pts


def _generate_cpu_metrics(base_ts: datetime) -> list[MetricPoint]:
    pts = []
    for i in range(12):
        ts = base_ts + timedelta(minutes=i * 5)
        cpu = min(30 + i * 6, 100)
        pts.append(MetricPoint(name="cpu_usage_percent", value=cpu, timestamp=ts, unit="%"))
    return pts


_METRIC_GENERATORS = {
    "oom_kill": _generate_oom_metrics,
    "db_connection_pool": _generate_db_pool_metrics,
    "cpu_spike": _generate_cpu_metrics,
}


# ---------------------------------------------------------------------------
# Public generators
# ---------------------------------------------------------------------------

def generate_mock_logs(
    scenario: Optional[str] = None,
    num_background_lines: int = 20,
) -> str:
    """
    Generate a mock log block.

    Args:
        scenario:              One of the keys in SCENARIOS.  If None, a random
                               one is chosen.
        num_background_lines:  Normal INFO lines added as background noise.

    Returns:
        Multi-line log string ready to be passed to the analysis pipeline.
    """
    if scenario is None:
        scenario = random.choice(list(SCENARIOS.keys()))

    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'.  Available: {list(SCENARIOS.keys())}")

    base_ts = datetime.utcnow() - timedelta(minutes=60)

    # Background INFO noise
    background_lines = _generate_background_lines(base_ts, num_background_lines)

    # Scenario-specific error lines
    ts_str = (base_ts + timedelta(minutes=40)).strftime("%Y-%m-%dT%H:%M:%S")
    scenario_block = SCENARIOS[scenario]["log_template"].format(ts=ts_str)

    full_log = background_lines + "\n" + scenario_block
    logger.info("mock_logs_generated", scenario=scenario, lines=full_log.count("\n"))
    return full_log


def generate_mock_metrics(scenario: Optional[str] = None) -> list[MetricPoint]:
    """
    Generate mock metric points matching a scenario.
    Falls back to generic normal metrics if no specific generator exists.
    """
    base_ts = datetime.utcnow() - timedelta(hours=1)

    if scenario and scenario in _METRIC_GENERATORS:
        return _METRIC_GENERATORS[scenario](base_ts)

    # Generic metrics
    pts = []
    for i in range(12):
        ts = base_ts + timedelta(minutes=i * 5)
        pts.append(MetricPoint(name="cpu_usage_percent", value=random.uniform(30, 60), timestamp=ts, unit="%"))
        pts.append(MetricPoint(name="memory_used_percent", value=random.uniform(40, 70), timestamp=ts, unit="%"))
        pts.append(MetricPoint(name="error_rate_percent", value=random.uniform(0.1, 1.0), timestamp=ts, unit="%"))
    return pts


def list_scenarios() -> dict[str, str]:
    """Return a dict of {scenario_key: description}."""
    return {k: v["description"] for k, v in SCENARIOS.items()}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BACKGROUND_TEMPLATES = [
    "INFO  [app] HTTP 200 GET /api/v1/health 4ms",
    "INFO  [app] HTTP 200 POST /api/v1/events 12ms",
    "INFO  [app] Processed 1200 messages from Kafka topic=transactions",
    "INFO  [db] Query OK: SELECT * FROM users WHERE id=? (3ms)",
    "INFO  [cache] Cache hit ratio: 94.2%",
    "INFO  [app] Scheduled job 'cleanup_sessions' completed in 0.8s",
    "DEBUG [app] Connection pool stats: active=4, idle=16, waiting=0",
]


def _generate_background_lines(base_ts: datetime, count: int) -> str:
    lines = []
    for i in range(count):
        ts = (base_ts + timedelta(minutes=i * 2)).strftime("%Y-%m-%dT%H:%M:%S")
        template = random.choice(_BACKGROUND_TEMPLATES)
        lines.append(f"{ts} {template}")
    return "\n".join(lines)