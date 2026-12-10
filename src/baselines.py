from typing import Optional
from src.features import QueryFeatureExtractor
from src.predictors import MultiObjectivePredictors
from src.router import RoutingDecision


class BaselineRouters:
    def __init__(
        self,
        config_path: str = "configs/models.yaml",
        logs_path: str = "data/profiling_logs.csv",
    ):
        self.extractor = QueryFeatureExtractor()
        self.predictors = MultiObjectivePredictors(config_path=config_path, logs_path=logs_path)

    def _build_decision(
        self, tier: str, prompt: str, user_context: str, latency_sla_sec: Optional[float], score: float = 0.0
    ) -> RoutingDecision:
        features = self.extractor.extract(prompt, user_context=user_context, latency_sla_sec=latency_sla_sec)
        preds = self.predictors.predict_all(features)
        sla = features.latency_sla_sec
        sla_ok = True if sla is None else (preds[tier]["latency"] <= sla)
        return RoutingDecision(
            selected_tier=tier,
            sla_satisfied=sla_ok,
            fallback_triggered=False,
            objective_score=round(score, 4),
            predictions=preds,
            features=features,
        )

    def always_large(self, prompt: str, user_context: str = "realtime_chat", latency_sla_sec: Optional[float] = None) -> RoutingDecision:
        return self._build_decision("model_c", prompt, user_context, latency_sla_sec)

    def always_small(self, prompt: str, user_context: str = "realtime_chat", latency_sla_sec: Optional[float] = None) -> RoutingDecision:
        return self._build_decision("model_a", prompt, user_context, latency_sla_sec)

    def cost_only(self, prompt: str, user_context: str = "realtime_chat", latency_sla_sec: Optional[float] = None) -> RoutingDecision:
        features = self.extractor.extract(prompt, user_context=user_context, latency_sla_sec=latency_sla_sec)
        preds = self.predictors.predict_all(features)
        max_cost = max(p["cost"] for p in preds.values()) or 1.0

        # Pure accuracy-vs-cost trade-off (ignores latency & SLA completely)
        best_tier = min(
            preds.keys(),
            key=lambda m: 0.45 * (preds[m]["cost"] / max_cost) - 0.55 * preds[m]["quality"],
        )
        return self._build_decision(best_tier, prompt, user_context, latency_sla_sec)