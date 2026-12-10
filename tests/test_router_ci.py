import pytest
from fastapi.testclient import TestClient

from server import app
from src.router import select_optimal_model
from src.agent import safe_calculator_tool

client = TestClient(app)


def test_fastapi_endpoints():
    """Verify FastAPI server boots and serves UI + Pareto endpoints."""
    assert client.get("/").status_code == 200
    assert client.get("/api/pareto").status_code == 200


def test_deterministic_ast_calculator():
    """Validate Node 2 safe AST math engine computes exact arithmetic."""
    res = safe_calculator_tool("(450 * 0.18) + 1200")
    assert res is not None
    assert float(res) == pytest.approx(1281.0, rel=1e-5)


def test_ml_router_sla_constraint():
    """Verify ML router disqualifies slow tiers when SLA budget is tight."""
    candidates = {
        "model_a": {"pred_cost": 0.0001, "pred_latency": 0.45, "pred_quality": 0.78},
        "model_b": {"pred_cost": 0.0005, "pred_latency": 1.40, "pred_quality": 0.89},
        "model_c": {"pred_cost": 0.0012, "pred_latency": 2.60, "pred_quality": 0.96},
    }
    chosen = select_optimal_model(
        candidates=candidates,
        budget_sec=0.80,
        alpha=0.20,
        beta=0.20,
        gamma=0.60,
    )
    assert chosen == "model_a"


def test_ml_router_quality_preference():
    """Verify ML router selects model_c when quality weight gamma dominates."""
    candidates = {
        "model_a": {"pred_cost": 0.0001, "pred_latency": 0.45, "pred_quality": 0.78},
        "model_b": {"pred_cost": 0.0005, "pred_latency": 1.40, "pred_quality": 0.89},
        "model_c": {"pred_cost": 0.0012, "pred_latency": 2.60, "pred_quality": 0.96},
    }
    chosen = select_optimal_model(
        candidates=candidates,
        budget_sec=5.0,
        alpha=0.05,
        beta=0.05,
        gamma=0.90,
    )
    assert chosen == "model_c"
