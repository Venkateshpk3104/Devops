import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()


class UnifiedLLMClient:
    """
    Model-agnostic Groq client tracking real wall-clock latency,
    real prompt/completion token counts, and token-proportional cost.
    """

    def __init__(
        self,
        config_path: str = "configs/models.yaml",
        cache_path: str = "data/cache.json",
        use_cache: bool = True,
    ):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.models: Dict[str, Dict[str, Any]] = self.config["models"]
        self.use_cache = use_cache
        self.cache_file = Path(cache_path)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, Dict[str, Any]] = self._load_cache()

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not found in environment or .env file.")

        self.client = OpenAI(
            api_key=api_key,
            base_url=self.config.get("provider", {}).get("base_url") or self.config.get("base_url", "https://api.groq.com/openai/v1"),
        )

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        if self.use_cache and self.cache_file.exists():
            try:
                return json.loads(self.cache_file.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        if self.use_cache:
            self.cache_file.write_text(json.dumps(self._cache, indent=2))

    def _cache_key(self, model_id: str, prompt: str, temperature: float, max_tokens: int) -> str:
        raw = f"{model_id}|{temperature}|{max_tokens}|{prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _compute_real_token_cost(self, tier: str, prompt_tokens: int, completion_tokens: int) -> float:
        # Tier rate per 1K tokens proportional to model capacity (0.1 / 0.5 / 2.0 per 1K tokens)
        cfg = self.models[tier]
        default_rates = {"model_a": 0.1, "model_b": 0.5, "model_c": 2.0}
        tier_rate_per_1k = float(
            cfg.get("cost_per_request")
            or cfg.get("simulated_cost")
            or cfg.get("cost")
            or cfg.get("cost_weight")
            or default_rates.get(tier, 0.5)
        )
        total_tokens = max(1, prompt_tokens + completion_tokens)
        return round((total_tokens / 1000.0) * tier_rate_per_1k, 6)

    def generate(
        self,
        tier: str,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        max_retries: int = 4,
        step_sla_sec: float | None = None,
    ) -> Dict[str, Any]:
        if tier not in self.models:
            raise ValueError(f"Unknown model tier '{tier}'. Expected one of {list(self.models.keys())}")

        model_cfg = self.models[tier]
        model_id = model_cfg["model_id"]
        key = self._cache_key(model_id, prompt, temperature, max_tokens)

        if self.use_cache and key in self._cache:
            cached = self._cache[key].copy()
            cached["from_cache"] = True
            return cached

        backoff = 2.0
        for attempt in range(max_retries):
            try:
                t0 = time.perf_counter()
                extra_kwargs = {}
                if step_sla_sec is not None and step_sla_sec < 3.0:
                    if "qwen3" in model_id.lower():
                        extra_kwargs["reasoning_effort"] = "none"
                    elif "gpt-oss" in model_id.lower():
                        extra_kwargs["reasoning_effort"] = "low"

                completion = self.client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **extra_kwargs,
                )
                latency_sec = round(time.perf_counter() - t0, 4)

                text = completion.choices[0].message.content or ""
                usage = completion.usage
                in_tok = usage.prompt_tokens if usage else 0
                out_tok = usage.completion_tokens if usage else 0
                real_cost = self._compute_real_token_cost(tier, in_tok, out_tok)

                result = {
                    "tier": tier,
                    "model_id": model_id,
                    "response": text.strip(),
                    "latency_sec": latency_sec,
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "simulated_cost": real_cost,
                    "from_cache": False,
                }
                if self.use_cache:
                    self._cache[key] = result
                    self._save_cache()
                return result

            except RateLimitError:
                if attempt == max_retries - 1:
                    raise
                time.sleep(backoff)
                backoff *= 2.0

        raise RuntimeError(f"Failed to get response from {model_id} after {max_retries} retries.")
