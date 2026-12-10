from prometheus_client import Counter, Histogram, Gauge

ROUTER_DECISIONS = Counter(
    "router_decisions_total",
    "Total routing decisions made by the latency-aware router",
    ["tier", "model_id", "task_type", "step"],
)

ROUTER_LATENCY = Histogram(
    "router_step_latency_seconds",
    "Observed execution latency per routed step",
    ["tier", "model_id", "task_type"],
    buckets=(0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 15.0),
)

ROUTER_COST = Counter(
    "router_simulated_cost_total",
    "Cumulative simulated token cost across routed requests",
    ["tier", "model_id", "task_type"],
)

ROUTER_SLA_VIOLATIONS = Counter(
    "router_sla_violations_total",
    "Number of requests exceeding total SLA latency budget",
    ["task_type"],
)

ROUTER_UCB_SIGMA = Gauge(
    "router_ucb_latency_std_seconds",
    "Current residual latency standard deviation (sigma) tracked per model tier",
    ["tier"],
)

ROUTER_ONLINE_SAMPLES = Gauge(
    "router_online_training_rows",
    "Total live telemetry rows used in recency-weighted retraining",
)
