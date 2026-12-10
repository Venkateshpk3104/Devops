from dataclasses import dataclass
from typing import Dict, Optional

from src.features import QueryFeatureExtractor, QueryFeatures
from src.predictors import MultiObjectivePredictors


@dataclass
class RoutingDecision:
    selected_tier: str
    sla_satisfied: bool
    fallback_triggered: bool
    objective_score: float
    predictions: Dict[str, Dict[str, float]]
    features: QueryFeatures


class LatencyAwareRouter:
    """
    Constrained Multi-Objective LLM Router:
    Selects m* = argmin_m (alpha * C_m + beta * L_m - gamma * Q_m)
    subject to L_m <= L_max.
    """

    def __init__(
        self,
        alpha: float = 0.30,
        beta: float = 0.30,
        gamma: float = 0.40,
        config_path: str = "configs/models.yaml",
        logs_path: str = "data/profiling_logs.csv",
    ):
        if abs((alpha + beta + gamma) - 1.0) > 1e-5:
            raise ValueError(f"Weights alpha + beta + gamma must sum to 1.0 (got {alpha + beta + gamma})")

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.extractor = QueryFeatureExtractor()
        self.predictors = MultiObjectivePredictors(config_path=config_path, logs_path=logs_path)

    def route(
        self,
        prompt: str,
        user_context: str = "realtime_chat",
        latency_sla_sec: Optional[float] = None,
        task_type_override: Optional[str] = None,
    ) -> RoutingDecision:
        features = self.extractor.extract(
            prompt=prompt,
            user_context=user_context,
            latency_sla_sec=latency_sla_sec,
            task_type_override=task_type_override,
        )
        preds = self.predictors.predict_all(features)

        # 1. Filter by hard latency SLA constraint: L_m <= L_max
        sla = features.latency_sla_sec
        if sla is not None:
            feasible = [m for m, p in preds.items() if p["latency"] <= sla]
        else:
            feasible = list(preds.keys())

        # Cost-aware fast fallback if no model meets an ultra-strict SLA
        fallback_triggered = False
        if not feasible:
            fastest_tier = min(
                preds.keys(),
                key=lambda m: preds[m]["latency"] * (1.0 + 0.15 * preds[m]["cost"]),
            )
            feasible = [fastest_tier]
            fallback_triggered = True

        # 2. Normalize Cost and Latency across all tiers
        max_cost = max(p["cost"] for p in preds.values()) or 1.0
        max_lat = max(p["latency"] for p in preds.values()) or 1.0

        best_tier = feasible[0]
        best_score = float("inf")

        for m in feasible:
            norm_cost = preds[m]["cost"] / max_cost
            norm_lat = preds[m]["latency"] / max_lat
            qual = preds[m]["quality"]

            score = (self.alpha * norm_cost) + (self.beta * norm_lat) - (self.gamma * qual)
            if score < best_score:
                best_score = score
                best_tier = m

        sla_ok = True if sla is None else (preds[best_tier]["latency"] <= sla)

        return RoutingDecision(
            selected_tier=best_tier,
            sla_satisfied=sla_ok,
            fallback_triggered=fallback_triggered,
            objective_score=round(best_score, 4),
            predictions=preds,
            features=features,
        )

    def record_feedback(
        self,
        tier: str,
        model_id: str,
        prompt: str,
        latency_sec: float,
        simulated_cost: float,
        is_correct: int = 1,
        est_output_tokens: int = 120,
    ) -> int:
        """Extracts live prompt features and feeds real-time telemetry back into the ML predictors."""
        features = self.extractor.extract(prompt)
        return self.predictors.record_live_observation(
            tier=tier,
            model_id=model_id,
            task_type=getattr(features, "task_type", "factual"),
            est_input_tokens=int(getattr(features, "est_input_tokens", getattr(features, "token_count", len(prompt.split()) * 1.3))),
            est_output_tokens=int(est_output_tokens),
            complexity_score=float(getattr(features, "complexity_score", 0.5)),
            latency_sec=latency_sec,
            simulated_cost=simulated_cost,
            is_correct=is_correct,
        )
