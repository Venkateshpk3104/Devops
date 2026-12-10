import json
from pathlib import Path
import pandas as pd
import yaml

def run_evaluation():
    prof_path = Path("data/profiling_logs.csv")
    policy_path = Path("results/tuned_policy.json")
    cfg_path = Path("configs/models.yaml")

    if not prof_path.exists():
        raise FileNotFoundError("data/profiling_logs.csv not found.")

    df = pd.read_csv(prof_path)
    models_cfg = yaml.safe_load(cfg_path.read_text()).get("models", {}) if cfg_path.exists() else {}
    tiers = list(models_cfg.keys()) or sorted(df["tier"].unique().tolist())

    policy = {"alpha": 0.337, "beta": 0.328, "gamma": 0.335}
    if policy_path.exists():
        policy = json.loads(policy_path.read_text())

    alpha = float(policy.get("alpha", 0.337))
    beta = float(policy.get("beta", 0.328))
    gamma = float(policy.get("gamma", 0.335))

    # Empirical lookup table per (tier, task_type)
    stats = (
        df.groupby(["tier", "task_type"], as_index=False)
        .agg(
            mean_lat=("latency_sec", "mean"),
            std_lat=("latency_sec", "std"),
            mean_cost=("simulated_cost", "mean"),
            mean_acc=("is_correct", "mean"),
        )
        .fillna(0.0)
    )

    # Evaluate across representative SLA budgets per task
    sla_map = {"factual": 1.2, "summarization": 1.5, "reasoning": 2.0, "coding": 3.5}
    queries = df[["query_id", "task_type"]].drop_duplicates().to_dict(orient="records")

    strategies = {
        "Always Small (model_a)": [],
        "Always Large (model_c)": [],
        "Cost-Only Router (No SLA)": [],
        "Latency-Aware Router (Ours)": [],
    }

    max_lat = max(stats["mean_lat"].max(), 1e-6)
    max_cost = max(stats["mean_cost"].max(), 1e-6)

    for q in queries:
        task = q["task_type"]
        sla = sla_map.get(task, 2.5)
        t_stats = stats[stats["task_type"] == task].set_index("tier")

        for strat in strategies:
            if strat == "Always Small (model_a)":
                chosen = tiers[0]
            elif strat == "Always Large (model_c)":
                chosen = tiers[-1]
            elif strat == "Cost-Only Router (No SLA)":
                # Minimizes cost - quality without latency or SLA constraints
                chosen = min(
                    t_stats.index,
                    key=lambda m: (beta * (t_stats.loc[m, "mean_cost"] / max_cost)) - (gamma * t_stats.loc[m, "mean_acc"]),
                )
            else:
                # Multi-objective Latency-Aware Router with UCB SLA filter (mu + 0.5*sigma <= SLA)
                eligible = [
                    m for m in t_stats.index
                    if (t_stats.loc[m, "mean_lat"] + 0.5 * t_stats.loc[m, "std_lat"]) <= sla
                ]
                pool = eligible if eligible else list(t_stats.index)
                chosen = min(
                    pool,
                    key=lambda m: (
                        alpha * (t_stats.loc[m, "mean_lat"] / max_lat)
                        + beta * (t_stats.loc[m, "mean_cost"] / max_cost)
                        - gamma * t_stats.loc[m, "mean_acc"]
                    ),
                )

            actual_row = df[(df["query_id"] == q["query_id"]) & (df["tier"] == chosen)]
            if actual_row.empty:
                actual_row = df[(df["task_type"] == task) & (df["tier"] == chosen)]
            row = actual_row.iloc[0]

            lat = float(row["latency_sec"])
            cost = float(row["simulated_cost"])
            acc = float(row["is_correct"])
            strategies[strat].append({
                "accuracy": acc,
                "latency_sec": lat,
                "cost": cost,
                "sla_violation": 1.0 if lat > sla else 0.0,
            })

    summary_rows = []
    for strat, records in strategies.items():
        sdf = pd.DataFrame(records)
        summary_rows.append({
            "method": strat,
            "accuracy_pct": round(sdf["accuracy"].mean() * 100, 1),
            "avg_latency_s": round(sdf["latency_sec"].mean(), 3),
            "avg_cost": round(sdf["cost"].mean(), 4),
            "sla_violation_pct": round(sdf["sla_violation"].mean() * 100, 1),
        })

    out_df = pd.DataFrame(summary_rows)
    Path("results").mkdir(exist_ok=True)
    out_df.to_csv("results/evaluation_summary.csv", index=False)
    print("\n=== Project 2 Multi-Baseline Evaluation Summary ===")
    print(out_df.to_string(index=False))

if __name__ == "__main__":
    run_evaluation()
