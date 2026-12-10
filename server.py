import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
from fastapi import FastAPI, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.agent import LatencyAwareAgent
from src.telemetry import (
    ROUTER_COST,
    ROUTER_DECISIONS,
    ROUTER_LATENCY,
    ROUTER_ONLINE_SAMPLES,
    ROUTER_SLA_VIOLATIONS,
    ROUTER_UCB_SIGMA,
)

app = FastAPI(title="Latency-Aware Multi-Objective LLM Router")
agent = LatencyAwareAgent()


class QueryRequest(BaseModel):
    query: str
    budget_sec: float = 2.5
    alpha: float | None = None
    beta: float | None = None
    gamma: float | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _load_models_cfg() -> Dict[str, Any]:
    cfg_path = Path("configs/models.yaml")
    if cfg_path.exists():
        return yaml.safe_load(cfg_path.read_text()).get("models", {})
    return {}


def _load_prof_df() -> pd.DataFrame:
    prof_path = Path("data/profiling_logs.csv")
    return pd.read_csv(prof_path) if prof_path.exists() else pd.DataFrame()


def _load_live_df() -> pd.DataFrame:
    live_path = Path("data/live_training_logs.csv")
    return pd.read_csv(live_path) if live_path.exists() else pd.DataFrame()


def _normalize_trace(raw_trace: List[Dict[str, Any]], fallback_task: str) -> List[Dict[str, Any]]:
    normalized = []
    for idx, t in enumerate(raw_trace or [], 1):
        tier = t.get("tier") or t.get("selected_tier") or t.get("chosen_tier") or ""
        model_id = t.get("model_id") or t.get("model") or t.get("selected_model") or ""
        step_name = t.get("step") or t.get("node") or t.get("stage") or f"Step_{idx}"
        task_type = t.get("task_type") or t.get("task") or fallback_task
        step_budget = float(
            t.get("step_budget_sec")
            or t.get("step_sla_sec")
            or t.get("step_sla")
            or t.get("budget_sec")
            or 0.0
        )
        lat = float(t.get("latency_sec") or t.get("actual_latency_sec") or t.get("latency") or 0.0)
        cost = float(t.get("cost") or t.get("simulated_cost") or t.get("step_cost") or 0.0)
        normalized.append({
            "step": step_name,
            "tier": tier,
            "model_id": model_id,
            "task_type": task_type,
            "step_budget_sec": round(step_budget, 4),
            "latency_sec": round(lat, 4),
            "cost": round(cost, 6),
        })
    return normalized


def _generate_dynamic_insights(prof_df: pd.DataFrame, live_df: pd.DataFrame) -> List[Dict[str, str]]:
    """Computes data-driven empirical insights directly from profiling_logs.csv and live_training_logs.csv."""
    if prof_df.empty:
        return []

    insights = []
    grouped = prof_df.groupby(["tier", "model_id", "task_type"], as_index=False).agg(
        accuracy=("is_correct", "mean"),
        avg_latency_s=("latency_sec", "mean"),
        avg_cost=("simulated_cost", "mean"),
    )

    tier_lat = prof_df.groupby(["tier", "model_id"], as_index=False).agg(
        avg_latency_s=("latency_sec", "mean"),
        avg_cost=("simulated_cost", "mean"),
        accuracy=("is_correct", "mean"),
    )

    fastest = tier_lat.sort_values("avg_latency_s").iloc[0]
    fastest_best_task = grouped[grouped["tier"] == fastest["tier"]].sort_values("accuracy", ascending=False).iloc[0]
    insights.append({
        "tier": fastest["tier"],
        "title": f"Fastest Tier: {fastest['tier']} ({fastest['model_id']})",
        "body": (
            f"Averages {fastest['avg_latency_s']:.2f}s latency and {fastest['avg_cost']:.4f} cost across "
            f"{len(prof_df[prof_df['tier'] == fastest['tier']])} samples, peaking at "
            f"{fastest_best_task['accuracy']*100:.1f}% accuracy on {fastest_best_task['task_type']}."
        ),
    })

    slowest_cell = grouped.sort_values("avg_latency_s", ascending=False).iloc[0]
    best_coding = grouped[grouped["task_type"] == "coding"].sort_values("accuracy", ascending=False)
    coding_note = (
        f"Leads coding at {best_coding.iloc[0]['accuracy']*100:.1f}% accuracy ({best_coding.iloc[0]['tier']}), while "
        if not best_coding.empty else ""
    )
    insights.append({
        "tier": slowest_cell["tier"],
        "title": f"Latency Bottleneck Guard: {slowest_cell['tier']} on {slowest_cell['task_type']}",
        "body": (
            f"{coding_note}{slowest_cell['tier']} ({slowest_cell['model_id']}) spikes to "
            f"{slowest_cell['avg_latency_s']:.2f}s mean latency on {slowest_cell['task_type']}—automatically bypassed under tight SLAs."
        ),
    })

    highest_acc = tier_lat.sort_values("accuracy", ascending=False).iloc[0]
    cheapest_cost = max(tier_lat["avg_cost"].min(), 1e-6)
    cost_ratio = highest_acc["avg_cost"] / cheapest_cost
    live_note = (
        f" Live router averages {live_df['latency_sec'].mean():.2f}s across {len(live_df)} online runs."
        if not live_df.empty else ""
    )
    insights.append({
        "tier": highest_acc["tier"],
        "title": f"Highest Accuracy Tier: {highest_acc['tier']} ({highest_acc['model_id']})",
        "body": (
            f"Delivers {highest_acc['accuracy']*100:.1f}% overall accuracy in {highest_acc['avg_latency_s']:.2f}s mean latency "
            f"at {cost_ratio:.1f}x the cost of the cheapest tier.{live_note}"
        ),
    })

    return insights


@app.get("/api/insights")
def get_insights() -> Dict[str, Any]:
    models_cfg = _load_models_cfg()
    prof_df = _load_prof_df()
    live_df = _load_live_df()
    policy_path = Path("results/tuned_policy.json")

    policy = {}
    if policy_path.exists():
        try:
            policy = json.loads(policy_path.read_text())
        except Exception:
            policy = {}

    tasks_list = sorted(prof_df["task_type"].unique().tolist()) if not prof_df.empty else []
    tiers_list = list(models_cfg.keys()) if models_cfg else (
        sorted(prof_df["tier"].unique().tolist()) if not prof_df.empty else []
    )

    tier_task_matrix = []
    tier_summary = []
    if not prof_df.empty:
        grouped = (
            prof_df.groupby(["tier", "model_id", "task_type"], as_index=False)
            .agg(
                samples=("is_correct", "count"),
                accuracy=("is_correct", "mean"),
                avg_latency_s=("latency_sec", "mean"),
                p95_latency_s=("latency_sec", lambda s: float(s.quantile(0.95))),
                avg_cost=("simulated_cost", "mean"),
            )
        )
        tier_task_matrix = grouped.round(4).to_dict(orient="records")

        t_sum = (
            prof_df.groupby(["tier", "model_id"], as_index=False)
            .agg(
                samples=("is_correct", "count"),
                accuracy=("is_correct", "mean"),
                avg_latency_s=("latency_sec", "mean"),
                p95_latency_s=("latency_sec", lambda s: float(s.quantile(0.95))),
                avg_cost=("simulated_cost", "mean"),
            )
        )
        tier_summary = t_sum.round(4).to_dict(orient="records")

    ucb_sigma = {
        k: round(float(v), 4)
        for k, v in getattr(agent.router.predictors, "latency_std", {}).items()
    }

    live_recent = []
    live_stats = {
        "total_live_rows": int(len(live_df)),
        "live_accuracy": round(float(live_df["is_correct"].mean()), 4) if not live_df.empty and "is_correct" in live_df else 0.0,
        "live_avg_latency_s": round(float(live_df["latency_sec"].mean()), 4) if not live_df.empty and "latency_sec" in live_df else 0.0,
        "live_avg_cost": round(float(live_df["simulated_cost"].mean()), 6) if not live_df.empty and "simulated_cost" in live_df else 0.0,
        "tier_distribution": live_df["tier"].value_counts().to_dict() if not live_df.empty and "tier" in live_df else {},
        "task_distribution": live_df["task_type"].value_counts().to_dict() if not live_df.empty and "task_type" in live_df else {},
    }
    if not live_df.empty:
        live_recent = live_df.tail(15).iloc[::-1].fillna("").to_dict(orient="records")

    return {
        "models": models_cfg,
        "tiers": tiers_list,
        "tasks": tasks_list,
        "policy_weights": policy,
        "ucb_latency_std": ucb_sigma,
        "profiling_rows": int(len(prof_df)),
        "tier_summary": tier_summary,
        "tier_task_matrix": tier_task_matrix,
        "dynamic_insights": _generate_dynamic_insights(prof_df, live_df),
        "live_stats": live_stats,
        "live_recent": live_recent,
        "eval_summary": pd.read_csv("results/evaluation_summary.csv").to_dict(orient="records") if Path("results/evaluation_summary.csv").exists() else [],
    }


@app.post("/route")
def route_query(req: QueryRequest):
    models_cfg = _load_models_cfg()
    if req.alpha is not None and req.beta is not None and req.gamma is not None:
        total_w = max(req.alpha + req.beta + req.gamma, 1e-6)
        agent.router.alpha = req.alpha / total_w
        agent.router.beta = req.beta / total_w
        agent.router.gamma = req.gamma / total_w
    state = agent.run(req.query.strip(), total_latency_budget_sec=req.budget_sec)
    answer_text = str(state.get("draft_answer") or state.get("final_answer") or "").strip()

    feats = agent.router.extractor.extract(req.query.strip())
    detected_task = feats.task_type

    raw_trace = state.get("execution_trace") or state.get("routing_trace") or []
    trace = _normalize_trace(raw_trace, fallback_task=detected_task)

    total_time = round(sum(t["latency_sec"] for t in trace), 4)
    total_cost = round(sum(t["cost"] for t in trace), 6)

    exec_steps = [t for t in trace if "Executor" in t["step"] or "exec" in t["step"].lower()]
    primary_step = exec_steps[-1] if exec_steps else (trace[-1] if trace else {"tier": "", "model_id": ""})

    prof_df = _load_prof_df()
    baselines = []
    tiers_order = list(models_cfg.keys()) if models_cfg else (
        sorted(prof_df["tier"].unique().tolist()) if not prof_df.empty else []
    )
    if not prof_df.empty:
        sub = prof_df[prof_df["task_type"] == detected_task]
        if sub.empty:
            sub = prof_df
        for tier in tiers_order:
            t_df = sub[sub["tier"] == tier]
            if not t_df.empty:
                baselines.append({
                    "tier": tier,
                    "model_id": t_df["model_id"].iloc[0],
                    "latency_sec": round(float(t_df["latency_sec"].mean()), 4),
                    "cost": round(float(t_df["simulated_cost"].mean()), 6),
                    "accuracy_pct": round(float(t_df["is_correct"].mean()) * 100, 1),
                })

    max_baseline_cost = max([b["cost"] for b in baselines], default=0.0)
    cost_saved_pct = round(max(0.0, (1.0 - (total_cost / max_baseline_cost)) * 100), 1) if max_baseline_cost > 0 else 0.0

    for entry in trace:
        ROUTER_DECISIONS.labels(
            tier=entry["tier"] or "unknown",
            model_id=entry["model_id"] or "unknown",
            task_type=entry["task_type"],
            step=entry["step"],
        ).inc()
        ROUTER_LATENCY.labels(
            tier=entry["tier"] or "unknown",
            model_id=entry["model_id"] or "unknown",
            task_type=entry["task_type"],
        ).observe(entry["latency_sec"])
        ROUTER_COST.labels(
            tier=entry["tier"] or "unknown",
            model_id=entry["model_id"] or "unknown",
            task_type=entry["task_type"],
        ).inc(entry["cost"])

    if total_time > req.budget_sec:
        ROUTER_SLA_VIOLATIONS.labels(task_type=detected_task).inc()

    for tier, sigma in getattr(agent.router.predictors, "latency_std", {}).items():
        ROUTER_UCB_SIGMA.labels(tier=tier).set(float(sigma))

    live_df = _load_live_df()
    live_count = int(len(live_df))
    ROUTER_ONLINE_SAMPLES.set(live_count)

    return {
        "answer": answer_text,
        "detected_task": detected_task,
        "semantic_confidence": round(float(getattr(feats, "semantic_confidence", 0.0)), 3),
        "complexity_score": round(float(feats.complexity_score), 3),
        "live_training_samples": state.get("live_training_samples", 0),
        "primary_tier": max(trace, key=lambda s: {"model_a": 1, "model_b": 2, "model_c": 3}.get(s.get("tier", "model_a"), 0))["tier"],
        "primary_model": primary_step["model_id"],
        "total_latency_sec": total_time,
        "budget_sec": req.budget_sec,
        "sla_met": total_time <= req.budget_sec,
        "total_cost": total_cost,
        "cost_saved_vs_max_pct": cost_saved_pct,
        "query_baselines": baselines,
        "live_training_rows": live_count,
        "trace": trace,
    }



@app.get("/api/pareto")
def get_pareto_frontier():
    """Computes live Cost vs. Accuracy Pareto frontier comparing static tiers against Adaptive Router."""
    import pandas as pd
    prof = pd.read_csv("data/profiling_logs.csv")
    live_p = Path("data/live_training_logs.csv")
    if live_p.exists():
        live = pd.read_csv(live_p)
        if not live.empty:
            prof = pd.concat([prof, live], ignore_index=True)

    points = []
    for tier, grp in prof.groupby("tier"):
        points.append({
            "policy": tier,
            "mean_cost": round(float(grp["simulated_cost"].mean()), 5),
            "mean_latency": round(float(grp["latency_sec"].mean()), 3),
            "accuracy": round(float(grp["is_correct"].mean()) * 100, 1),
            "samples": int(len(grp)),
        })

    if live_p.exists() and len(pd.read_csv(live_p)) > 0:
        ldf = pd.read_csv(live_p)
        points.append({
            "policy": "adaptive_5agent_router",
            "mean_cost": round(float(ldf["simulated_cost"].mean()), 5),
            "mean_latency": round(float(ldf["latency_sec"].mean()), 3),
            "accuracy": round(float(ldf["is_correct"].mean()) * 100, 1),
            "samples": int(len(ldf)),
        })
    return {"pareto_points": points}


@app.get("/api/export/csv")
def export_telemetry_csv():
    """Downloads live production telemetry logs as CSV."""
    from fastapi.responses import FileResponse
    live_p = Path("data/live_training_logs.csv")
    target = live_p if live_p.exists() else Path("data/profiling_logs.csv")
    return FileResponse(path=str(target), filename="router_telemetry_logs.csv", media_type="text/csv")

app.mount("/", StaticFiles(directory="static", html=True), name="frontend")
