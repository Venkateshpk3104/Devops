from dataclasses import dataclass
import re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


@dataclass
class QueryFeatures:
    task_type: str
    est_input_tokens: int
    est_output_tokens: int
    complexity_score: float
    constraint_count: int = 0
    semantic_confidence: float = 0.0
    latency_sla_sec: float = 2.0
    context_tokens: int = 0
    total_tokens: int = 0


class FeatureExtractor:
    """Real-time hybrid semantic + structural query feature extractor (~4ms on CPU)."""

    _MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    _tokenizer = None
    _model = None
    _proto_embeddings = None

    _TASK_PROTOTYPES = {
        "factual": [
            "What is the capital city, date, definition, or quick factual answer?",
            "Convert units, currencies, or state a direct historical or scientific fact.",
        ],
        "summarization": [
            "Summarize this article, meeting transcript, conversation, or text into bullet points.",
            "Condense, rewrite, paraphrase, or extract key takeaways from the provided passage.",
        ],
        "reasoning": [
            "Solve this multi-step math word problem, probability, finance calculation, or logic puzzle.",
            "Compare trade-offs, analyze why something happens step by step, and compute the exact answer.",
        ],
        "coding": [
            "Write a Python function, SQL query, algorithm, regex, or debug this software code.",
            "Implement a data structure, optimize time complexity, or fix a programming bug.",
        ],
    }

    _OUTPUT_MULTIPLIERS = {
        "factual": 1.2,
        "summarization": 0.45,
        "reasoning": 2.4,
        "coding": 3.0,
    }

    def __init__(self):
        self._ensure_encoder()

    @classmethod
    def _ensure_encoder(cls):
        if cls._model is None:
            cls._tokenizer = AutoTokenizer.from_pretrained(cls._MODEL_NAME)
            cls._model = AutoModel.from_pretrained(cls._MODEL_NAME)
            cls._model.eval()

            proto_vecs = {}
            for task, texts in cls._TASK_PROTOTYPES.items():
                emb = cls._encode(texts).mean(dim=0)
                proto_vecs[task] = emb / emb.norm(p=2)
            cls._proto_embeddings = proto_vecs

    @classmethod
    @torch.no_grad()
    def _encode(cls, texts: list[str]) -> torch.Tensor:
        encoded = cls._tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        out = cls._model(**encoded)
        mask = encoded["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return pooled

    def extract(
        self,
        prompt: str,
        user_context: str = "",
        task_type_override: str | None = None,
        latency_sla_sec: float | None = None,
        **kwargs,
    ) -> QueryFeatures:
        text = f"{prompt} {user_context}".strip() if user_context else prompt.strip()
        lower = text.lower()
        words = text.split()
        est_input_tokens = max(1, int(len(words) * 1.33))

        # 1. Semantic classification via cosine similarity against task prototypes
        q_emb = self._encode([text])[0]
        q_emb = q_emb / torch.clamp(q_emb.norm(p=2), min=1e-9)

        scores = {
            task: float(torch.dot(q_emb, p_emb).item())
            for task, p_emb in self._proto_embeddings.items()
        }

        # Lightweight structural tie-breakers for explicit code blocks or long pasted summarization text
        if re.search(r"```|def\s+\w+\(|select\s+.+\s+from\s+", lower):
            scores["coding"] += 0.12
        if est_input_tokens > 110 and any(k in lower for k in ("summarize", "summary", "takeaways", "condense", "bullets")):
            scores["summarization"] += 0.15

        best_task = task_type_override if task_type_override in scores else max(scores, key=scores.get)
        sorted_vals = sorted(scores.values(), reverse=True)
        confidence = max(0.0, min(1.0, (sorted_vals[0] - sorted_vals[1]) * 4.0 + 0.5))

        # 2. Structural complexity signals (constraints, multi-hop questions, math/code density)
        constraints = len(re.findall(
            r"(if|unless|without|only|exact|step by step|edge cases?|thread[- ]safe|o\(|complexity|handling|assume|compounded)",
            lower,
        ))
        sub_questions = text.count("?") + len(re.findall(r"(and also|then|versus|vs\.?|compare)", lower))
        math_code_tokens = len(re.findall(r"[=+\-*/^%{}();<>]|\d+\.\d+|\d+", text))

        base_prior = {"factual": 0.15, "summarization": 0.35, "reasoning": 0.62, "coding": 0.72}[best_task]
        length_factor = min(0.20, est_input_tokens / 600.0)
        structural_boost = min(0.25, 0.04 * constraints + 0.03 * sub_questions + 0.015 * min(math_code_tokens, 6))
        complexity_score = round(min(1.0, max(0.05, base_prior + length_factor + structural_boost)), 4)

        # 3. Task-aware output token estimation
        mult = self._OUTPUT_MULTIPLIERS[best_task]
        if best_task == "summarization":
            est_output_tokens = max(35, min(220, int(est_input_tokens * mult)))
        else:
            est_output_tokens = max(25, min(512, int(max(30, est_input_tokens) * mult * (0.8 + 0.5 * complexity_score))))

        return QueryFeatures(
            task_type=best_task,
            est_input_tokens=est_input_tokens,
            est_output_tokens=est_output_tokens,
            complexity_score=complexity_score,
            constraint_count=constraints,
            semantic_confidence=round(confidence, 4),
            latency_sla_sec=float(latency_sla_sec) if latency_sla_sec is not None else 2.0,
            context_tokens=max(0, int(len(user_context.split()) * 1.33)) if user_context else 0,
            total_tokens=est_input_tokens + est_output_tokens,
        )


QueryFeatureExtractor = FeatureExtractor
