import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, TypedDict

import numpy as np
import pandas as pd

from evaluate import evaluate_policy, plot_pareto_frontier
from profile_models import run_profiling
from src.agent import LatencyAwareAgent, HAS_LANGGRAPH
from src.baselines import BaselineRouters
from src.client import UnifiedLLMClient
from src.router import LatencyAwareRouter

try:
    from langgraph.graph import StateGraph, END
except ImportError:
    StateGraph = None
    END = None


class SystemOrchestratorState(TypedDict):
    logs_ready: bool
    best_weights: Tuple[float, float, float]
    best_metrics: Dict[str, Any]
    baseline_summary: List[Dict[str, Any]]
    tuning_history: List[Dict[str, Any]]


class SelfOptimizingAgenticSystem:
    """
    Top-level Agentic Controller that:
    1. Verifies/runs empirical model calibration (Profiling Node)
    2. Autonomously tunes (alpha, beta, gamma) router weights via Dirichlet simplex
       sampling against live empirical metrics (Policy-Tuning Agent Node)
    3. Dispatches live user queries through LatencyAwareAgent (Execution Node)
    """

    @staticmethod
    def sample_simplex_weights(n_samples: int = 12, seed: int = 42) -> List[Tuple[float, float, float]]:
        rng = np.random.default_rng(seed)
        raw = rng.dirichlet(np.ones(3), size=n_samples)
        weights: List[Tuple[float, float, float]] = []
        for a, b, _ in raw:
            a_r = round(float(a), 3)
            b_r = round(float(b), 3)
            g_r = round(max(0.0, 1.0 - a_r - b_r), 3)
            weights.append((a_r, b_r, g_r))
        return weights

    def __init__(self):
        self.client = UnifiedLLMClient()

    def calibration_node(self, state: SystemOrchestratorState) -> Dict[str, Any]:
        logs_path = Path("data/profiling_logs.csv")
        if not logs_path.exists():
            print("[Calibration Agent] Profiling logs missing. Running empirical calibration...")
            run_profiling()
        else:
            print("[Calibration Agent] Verified existing empirical logs at data/profiling_logs.csv.")
        return {"logs_ready": True}

    def policy_tuning_node(self, state: SystemOrchestratorState) -> Dict[str, Any]:
        print("\n[Policy-Tuning Agent] Evaluating baselines and searching optimal (alpha, beta, gamma) weights...")
        baselines = BaselineRouters()
        baseline_rows = [
            evaluate_policy("Always Large (C)", baselines.always_large, self.client),
            evaluate_policy("Always Small (A)", baselines.always_small, self.client),
            evaluate_policy("Cost-Only Router", baselines.cost_only, self.client),
        ]

        candidates = self.sample_simplex_weights(12)
        best_weights = candidates[0]
        best_utility = -float("inf")
        best_row: Dict[str, Any] = {}
        history: List[Dict[str, Any]] = []

        for alpha, beta, gamma in candidates:
            router = LatencyAwareRouter(alpha=alpha, beta=beta, gamma=gamma)
            metrics = evaluate_policy(f"Latency-Aware ({alpha},{beta},{gamma})", router.route, self.client)
            history.append(metrics)

            utility = (
                metrics["Accuracy (%)"]
                - 1.2 * metrics["SLA Violations (%)"]
                - 8.0 * metrics["Avg Cost (units)"]
            )
            if utility > best_utility:
                best_utility = utility
                best_weights = (alpha, beta, gamma)
                best_row = {**metrics, "Method": "Latency-Aware Router (Tuned)"}

        full_summary = baseline_rows + [best_row]
        summary_df = pd.DataFrame(full_summary)
        Path("results").mkdir(parents=True, exist_ok=True)
        summary_df.to_csv("results/benchmark_summary.csv", index=False)
        plot_pareto_frontier(summary_df, history, Path("results/pareto_frontier.png"))

        Path("results/tuned_policy.json").write_text(
            json.dumps({"alpha": best_weights[0], "beta": best_weights[1], "gamma": best_weights[2]}, indent=2)
        )

        print("\n================ AUTONOMOUS TUNING RESULTS ================")
        print(summary_df.to_string(index=False))
        print(f"\n[Policy-Tuning Agent] Selected optimal weights: alpha={best_weights[0]}, beta={best_weights[1]}, gamma={best_weights[2]}")
        print("===========================================================\n")

        return {
            "best_weights": best_weights,
            "best_metrics": best_row,
            "baseline_summary": baseline_rows,
            "tuning_history": history,
        }

    def run_optimization_graph(self) -> SystemOrchestratorState:
        initial: SystemOrchestratorState = {
            "logs_ready": False,
            "best_weights": (0.25, 0.30, 0.45),
            "best_metrics": {},
            "baseline_summary": [],
            "tuning_history": [],
        }
        if HAS_LANGGRAPH and StateGraph is not None:
            graph = StateGraph(SystemOrchestratorState)
            graph.add_node("calibrate", self.calibration_node)
            graph.add_node("tune_policy", self.policy_tuning_node)
            graph.set_entry_point("calibrate")
            graph.add_edge("calibrate", "tune_policy")
            graph.add_edge("tune_policy", END)
            return graph.compile().invoke(initial)

        state = {**initial, **self.calibration_node(initial)}
        state.update(self.policy_tuning_node(state))
        return state


def load_tuned_weights() -> Tuple[float, float, float]:
    policy_file = Path("results/tuned_policy.json")
    if policy_file.exists():
        data = json.loads(policy_file.read_text())
        return (data["alpha"], data["beta"], data["gamma"])
    return (0.25, 0.30, 0.45)


def run_agent_task(goal: str, budget_sec: float, weights: Tuple[float, float, float]) -> None:
    agent = LatencyAwareAgent(alpha=weights[0], beta=weights[1], gamma=weights[2])
    print("\n" + "=" * 75)
    print(f"USER QUERY : {goal}")
    print(f"SLA BUDGET : {budget_sec}s | Tuned Weights (α,β,γ): {weights} | LangGraph: {HAS_LANGGRAPH}")
    print("=" * 75)

    final_state = agent.run(goal, total_latency_budget_sec=budget_sec)

    # Online Learning: record live step telemetry and retrain predictors immediately
    is_verified = 1 if final_state.get("verified", True) else 0
    live_samples = 0
    for step in final_state.get("execution_trace", []):
        live_samples = agent.router.record_feedback(
            tier=step["selected_tier"],
            model_id=step["model_id"],
            prompt=step.get("prompt", goal),
            latency_sec=step["actual_latency_sec"],
            simulated_cost=step["simulated_cost"],
            is_correct=is_verified,
        )
    total_lat = sum(s["actual_latency_sec"] for s in final_state["execution_trace"])
    total_cost = sum(s["simulated_cost"] for s in final_state["execution_trace"])

    print("\n--- Per-Step Dynamic Routing Trace ---")
    for step in final_state["execution_trace"]:
        print(
            f"  {step['step']:<15} | Step SLA: {step['step_sla_sec']:<5}s | "
            f"Model: {step['selected_tier']} ({step['model_id']}) | "
            f"Lat: {step['actual_latency_sec']}s | Cost: {step['simulated_cost']}"
        )

    if final_state["tool_output"]:
        print(f"\nTool Output : {final_state['tool_output']}")
    print(f"Total Time  : {total_lat:.3f}s / {budget_sec}s | Total Cost: {total_cost:.6f}")
    print(f"Online Train: Predictors updated with live telemetry (total live rows: {live_samples})")
    print(f"\nFinal Answer:\n{final_state['draft_answer'].strip()}\n")


def main():
    parser = argparse.ArgumentParser(description="Latency-Aware Multi-Model GenAI & Agentic System")
    parser.add_argument(
        "--mode",
        choices=["interactive", "optimize", "all"],
        default="interactive",
        help="Execution mode: 'interactive' (user prompt input, default), 'optimize' (calibrate & tune), or 'all'",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Direct user query to execute (skips interactive loop if provided)",
    )
    parser.add_argument(
        "--budget",
        "-b",
        type=float,
        default=2.5,
        help="Total end-to-end latency SLA budget in seconds (default: 2.5)",
    )
    args = parser.parse_args()

    # Auto-calibrate/tune on first run if tuned_policy.json or profiling_logs.csv is missing
    if args.mode in ("all", "optimize") or not Path("results/tuned_policy.json").exists():
        orchestrator = SelfOptimizingAgenticSystem()
        orchestrator.run_optimization_graph()

    if args.mode == "optimize":
        return

    weights = load_tuned_weights()

    # Single user query passed via CLI argument
    if args.query:
        run_agent_task(args.query.strip(), budget_sec=args.budget, weights=weights)
        return

    # Interactive user input loop (default when running `python main.py`)
    print(f"Latency-Aware Agentic Router Ready (weights={weights}). Type 'exit' to quit.")
    while True:
        goal = input("\nEnter your query: ").strip()
        if not goal:
            continue
        if goal.lower() in ("exit", "quit"):
            break
        raw_budget = input("Enter latency SLA budget in seconds [default 2.5]: ").strip()
        try:
            budget = float(raw_budget) if raw_budget else 2.5
        except ValueError:
            print("Invalid number; using default 2.5s budget.")
            budget = 2.5
        run_agent_task(goal, budget_sec=budget, weights=weights)


if __name__ == "__main__":
    main()
