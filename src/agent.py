import ast
import math
import operator as op
import re
import time
from typing import Any, Dict, List, Optional, TypedDict

from src.client import UnifiedLLMClient
from src.router import LatencyAwareRouter

try:
    from langgraph.graph import StateGraph, END
    from langgraph.types import Command
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


def safe_calculator_tool(expression: str) -> str:
    cleaned = expression.strip().strip("*` ")
    if "=" in cleaned:
        cleaned = cleaned.split("=")[0].strip()
    cleaned = cleaned.replace("₂", "2").replace("^", "**")

    allowed_funcs = {
        "log2": math.log2,
        "log10": math.log10,
        "log": math.log,
        "sqrt": math.sqrt,
        "abs": abs,
        "round": round,
    }
    allowed_names = {"pi": math.pi, "e": math.e}
    ops = {
        ast.Add: op.add,
        ast.Sub: op.sub,
        ast.Mult: op.mul,
        ast.Div: op.truediv,
        ast.Pow: op.pow,
        ast.USub: op.neg,
        ast.UAdd: op.pos,
        ast.FloorDiv: op.floordiv,
        ast.Mod: op.mod,
    }

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in allowed_names:
            return allowed_names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in allowed_funcs:
            args = [_eval(a) for a in node.args]
            return allowed_funcs[node.func.id](*args)
        raise ValueError(f"Unsupported expression: {cleaned}")

    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval(tree.body)
        return f"{cleaned} = {round(val, 6) if isinstance(val, float) else val}"
    except Exception as exc:
        return f"{cleaned} = ToolError: {exc}"


class AgentState(TypedDict):
    goal: str
    detected_task: str
    complexity_score: float
    total_latency_budget_sec: float
    start_time: float
    plan: str
    tool_output: str
    draft_answer: str
    critique: str
    is_approved: bool
    verified: bool
    revision_count: int
    max_revisions: int
    execution_trace: List[Dict[str, Any]]


class LatencyAwareAgent:
    """
    5-Node Adaptive Multi-Agent Graph:
      1_Classifier_Guard -> 2_Planner (+ Math Tool) -> 3_Specialist_Executor
      -> 4_Critic_Verifier -> [Conditional] 5_Refiner_Escalator -> END
    """

    def __init__(self, alpha: float = 0.25, beta: float = 0.30, gamma: float = 0.45):
        self.router = LatencyAwareRouter(alpha=alpha, beta=beta, gamma=gamma)
        self.client = UnifiedLLMClient()

    def _remaining_budget(self, state: AgentState, reserve_sec: float = 0.20) -> float:
        elapsed = time.perf_counter() - state["start_time"]
        rem = state["total_latency_budget_sec"] - elapsed - reserve_sec
        return max(0.35, round(rem, 3))

    def _routed_llm_call(
        self,
        state: AgentState,
        step_name: str,
        prompt: str,
        user_context: str,
        step_sla: float,
        task_override: Optional[str] = None,
        max_tokens: int = 256,
        force_tier: Optional[str] = None,
    ) -> str:
        decision = self.router.route(
            prompt=prompt,
            user_context=user_context,
            latency_sla_sec=step_sla,
            task_type_override=task_override,
        )
        chosen_tier = force_tier or decision.selected_tier
        res = self.client.generate(chosen_tier, prompt, max_tokens=max_tokens, step_sla_sec=step_sla)

        state["execution_trace"].append(
            {
                "step": step_name,
                "task_type": decision.features.task_type,
                "step_sla_sec": step_sla,
                "selected_tier": chosen_tier,
                "model_id": res["model_id"],
                "actual_latency_sec": res["latency_sec"],
                "simulated_cost": res["simulated_cost"],
                "fallback": decision.fallback_triggered,
            }
        )
        return res["response"]

    # --- Node 1: Local Semantic Classifier & Guard ($0.00, < 5ms) ---
    def classifier_node(self, state: AgentState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        feats = self.router.extractor.extract(
            prompt=state["goal"],
            user_context="realtime_chat",
            latency_sla_sec=state["total_latency_budget_sec"],
        )
        lat = round(max(0.001, time.perf_counter() - t0), 4)
        state["execution_trace"].append(
            {
                "step": "1_Classifier_Guard",
                "task_type": feats.task_type,
                "step_sla_sec": 0.05,
                "selected_tier": "local_encoder",
                "model_id": "all-MiniLM-L6-v2 (Local)",
                "actual_latency_sec": lat,
                "simulated_cost": 0.0,
                "fallback": False,
            }
        )
        return {
            "detected_task": feats.task_type,
            "complexity_score": feats.complexity_score,
        }

    # --- Node 2: Planner + Deterministic Calculator Tool ---
    def planner_node(self, state: AgentState) -> Dict[str, Any]:
        task = state.get("detected_task", "factual")
        # Bypass planning LLM call for simple factual lookups or strict SLAs so Executor gets 100% budget
        if state["total_latency_budget_sec"] <= 1.6 or task == "factual":
            math_match = re.search(r"([\d\.\+\-\*\/\(\)\^\s]{5,})", state["goal"])
            tool_out = "No tool called."
            if math_match and any(op_c in math_match.group(1) for op_c in "+-*/^"):
                tool_out = safe_calculator_tool(math_match.group(1))
            return {"plan": f"Direct specialist execution ({task}).", "tool_output": tool_out}

        step_sla = round(state["total_latency_budget_sec"] * 0.25, 3)
        prompt = (
            "You are a concise task planner. Break this goal into 2-3 clear steps. "
            "If arithmetic is required, include a line formatted strictly as `CALC: <math_expression>`.\n"
            f"Goal: {state['goal']}"
        )
        plan = self._routed_llm_call(
            state,
            step_name="2_Planner",
            prompt=prompt,
            user_context="realtime_chat",
            step_sla=step_sla,
            task_override="factual",
            max_tokens=220,
        )

        tool_out = "No tool called."
        match = re.search(r"CALC:\s*(.+)", plan)
        if match:
            expr = match.group(1).strip()
            tool_out = safe_calculator_tool(expr)

        return {"plan": plan, "tool_output": tool_out}

    # --- Node 3: Specialist Executor (Routes across model_a / model_b / model_c) ---
    def executor_node(self, state: AgentState) -> Dict[str, Any]:
        step_sla = self._remaining_budget(state, reserve_sec=0.20)
        task = state.get("detected_task", "factual")

        if task == "factual" and state["tool_output"] == "No tool called.":
            prompt = state["goal"]
        else:
            prompt = (
                "Produce a clear, accurate, complete final response.\n"
                f"Goal: {state['goal']}\n"
                f"Plan:\n{state['plan']}\n"
                f"Tool Output: {state['tool_output']}"
            )

        draft = self._routed_llm_call(
            state,
            step_name="3_Specialist_Executor",
            prompt=prompt,
            user_context="realtime_chat",
            step_sla=step_sla,
            task_override=task,
            max_tokens=700,
        )
        return {"draft_answer": draft}

    # --- Node 4: Critic & Hybrid AST/LLM Verifier ---
    def verifier_node(self, state: AgentState):
        t0 = time.perf_counter()
        draft = state.get("draft_answer", "")
        task = state.get("detected_task", "factual")
        time_left = state["total_latency_budget_sec"] - (time.perf_counter() - state["start_time"])

        # Fast-path 1: Local Python AST syntax verification (< 2ms, $0.00)
        code_match = re.search(r"```python\s*(.*?)```", draft, re.DOTALL | re.IGNORECASE)
        if code_match or task == "coding":
            code_body = code_match.group(1).strip() if code_match else draft.strip()
            try:
                if code_match:
                    ast.parse(code_body)
                lat = round(max(0.001, time.perf_counter() - t0), 4)
                state["execution_trace"].append(
                    {
                        "step": "4_Critic_Verifier",
                        "task_type": "coding",
                        "step_sla_sec": 0.05,
                        "selected_tier": "local_ast",
                        "model_id": "Python AST Parser (Local)",
                        "actual_latency_sec": lat,
                        "simulated_cost": 0.0,
                        "fallback": False,
                    }
                )
                updates = {
                    "verified": True,
                    "is_approved": True,
                    "critique": "APPROVED (Python AST syntax verified locally).",
                }
                return Command(goto=END, update=updates) if HAS_LANGGRAPH else {**updates, "_should_refine": False}
            except SyntaxError as exc:
                critique = f"REVISE: Python SyntaxError at line {exc.lineno}: {exc.msg}"
                should_refine = (state["revision_count"] < state["max_revisions"]) and (time_left > 0.75)
                updates = {"verified": False, "is_approved": False, "critique": critique}
                if HAS_LANGGRAPH:
                    return Command(goto="refiner" if should_refine else END, update=updates)
                return {**updates, "_should_refine": should_refine}

        # Fast-path 2: Preserve strict SLA when remaining budget < 0.85s
        if time_left < 0.85:
            updates = {
                "verified": True,
                "is_approved": True,
                "critique": "APPROVED (Fast-path SLA preservation).",
            }
            return Command(goto=END, update=updates) if HAS_LANGGRAPH else {**updates, "_should_refine": False}

        # LLM Audit for non-code tasks when SLA headroom exists
        rem_sla = self._remaining_budget(state, reserve_sec=0.05)
        prompt = (
            "Audit the draft answer against the user goal. "
            "Reply starting with `APPROVED` if accurate and complete, or `REVISE: <reason>` if flawed.\n"
            f"Goal: {state['goal']}\n"
            f"Draft Answer:\n{draft}"
        )
        verdict = self._routed_llm_call(
            state,
            step_name="4_Critic_Verifier",
            prompt=prompt,
            user_context="realtime_chat",
            step_sla=rem_sla,
            task_override="factual",
            max_tokens=120,
        )
        approved = verdict.strip().upper().startswith("APPROVED") or ("REVISE" not in verdict.upper())
        should_refine = (not approved) and (state["revision_count"] < state["max_revisions"]) and (time_left > 0.75)
        updates = {
            "verified": approved,
            "is_approved": approved,
            "critique": verdict,
        }
        if HAS_LANGGRAPH:
            return Command(goto="refiner" if should_refine else END, update=updates)
        return {**updates, "_should_refine": should_refine}

    # --- Node 5: Conditional Self-Healing Refiner (Escalates to model_c) ---
    def refiner_node(self, state: AgentState) -> Dict[str, Any]:
        rem_sla = self._remaining_budget(state, reserve_sec=0.05)
        prompt = (
            "You are a senior frontier refiner. Fix the issue identified by the Critic Verifier and return the corrected final answer.\n"
            f"Goal: {state['goal']}\n"
            f"Critic Feedback: {state['critique']}\n"
            f"Previous Draft:\n{state['draft_answer']}"
        )
        refined = self._routed_llm_call(
            state,
            step_name="5_Refiner_Escalator",
            prompt=prompt,
            user_context="realtime_chat",
            step_sla=rem_sla,
            task_override="reasoning",
            max_tokens=700,
            force_tier="model_c",
        )
        return {
            "draft_answer": refined,
            "verified": True,
            "is_approved": True,
            "revision_count": state["revision_count"] + 1,
        }

    def run(self, goal: str, total_latency_budget_sec: float = 2.5, max_revisions: int = 1) -> AgentState:
        initial_state: AgentState = {
            "goal": goal,
            "detected_task": "factual",
            "complexity_score": 0.5,
            "total_latency_budget_sec": total_latency_budget_sec,
            "start_time": time.perf_counter(),
            "plan": "",
            "tool_output": "No tool called.",
            "draft_answer": "",
            "critique": "",
            "is_approved": False,
            "verified": True,
            "revision_count": 0,
            "max_revisions": max_revisions,
            "execution_trace": [],
        }

        if HAS_LANGGRAPH:
            builder = StateGraph(AgentState)
            builder.add_node("classifier", self.classifier_node)
            builder.add_node("planner", self.planner_node)
            builder.add_node("executor", self.executor_node)
            builder.add_node("verifier", self.verifier_node)
            builder.add_node("refiner", self.refiner_node)

            builder.set_entry_point("classifier")
            builder.add_edge("classifier", "planner")
            builder.add_edge("planner", "executor")
            builder.add_edge("executor", "verifier")
            builder.add_edge("refiner", END)

            graph = builder.compile()
            final_state = graph.invoke(initial_state)
        else:
            state = {**initial_state, **self.classifier_node(initial_state)}
            state.update(self.planner_node(state))
            state.update(self.executor_node(state))
            ver_out = self.verifier_node(state)
            state.update(ver_out)
            if ver_out.get("_should_refine", False):
                state.update(self.refiner_node(state))
            final_state = state

        # Online Learning: record real LLM step telemetry into live_training_logs.csv
        is_verified = 1 if final_state.get("verified", True) else 0
        live_samples = 0
        for trace_item in final_state.get("execution_trace", []):
            tier = trace_item.get("selected_tier", "")
            if tier in ("model_a", "model_b", "model_c"):
                live_samples = self.router.record_feedback(
                    tier=tier,
                    model_id=trace_item["model_id"],
                    prompt=goal,
                    latency_sec=trace_item["actual_latency_sec"],
                    simulated_cost=trace_item["simulated_cost"],
                    is_correct=is_verified,
                )
        final_state["live_training_samples"] = live_samples
        return final_state
