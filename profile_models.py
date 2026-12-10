import time
from pathlib import Path
import pandas as pd

from src.client import UnifiedLLMClient
from src.features import QueryFeatureExtractor

CALIBRATION_DATASET = [
    # --- Factual (4) ---
    {"task": "factual", "prompt": "What is the chemical symbol for gold? Reply with only the symbol.", "expected": "Au"},
    {"task": "factual", "prompt": "Which planet in our solar system has the most moons? Reply with only the planet name.", "expected": "Saturn"},
    {"task": "factual", "prompt": "Who wrote the play Romeo and Juliet? Reply with only the full name.", "expected": "Shakespeare"},
    {"task": "factual", "prompt": "What is the speed of light in vacuum rounded to the nearest integer in km/s? Reply with just the number.", "expected": "299792"},

    # --- Summarization (4) ---
    {
        "task": "summarization",
        "prompt": "Summarize this text in one sentence mentioning renewable energy and grid storage: "
                  "Global solar and wind installations reached record highs in 2025, driving down wholesale electricity prices. "
                  "However, grid operators increasingly rely on utility-scale lithium-ion and iron-air batteries to balance evening peak demand.",
        "expected": "batter",
    },
    {
        "task": "summarization",
        "prompt": "Provide a 1-sentence TL;DR mentioning latency and caching: "
                  "Modern microservices use distributed in-memory caches like Redis to serve repeated database queries in sub-millisecond time, "
                  "dramatically reducing tail latency and backend database CPU load during traffic spikes.",
        "expected": "latenc",
    },
    {
        "task": "summarization",
        "prompt": "Summarize the key finding in one sentence mentioning coral reefs: "
                  "Marine biologists studying the Great Barrier Reef observed that rising ocean temperatures trigger coral bleaching, "
                  "though deeper reef zones showed greater thermal resilience during summer heatwaves.",
        "expected": "coral",
    },
    {
        "task": "summarization",
        "prompt": "Summarize this paragraph in one sentence mentioning mRNA vaccines: "
                  "Unlike traditional vaccines that introduce weakened pathogens, mRNA vaccines deliver genetic instructions that teach human cells "
                  "to produce a harmless viral protein, triggering a targeted immune response with faster manufacturing turnaround.",
        "expected": "mrna",
    },

    # --- Reasoning (4) ---
    {"task": "reasoning", "prompt": "Solve step-by-step: A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed in km/h? End with 'Answer: <number>'.", "expected": "75"},
    {"task": "reasoning", "prompt": "Solve step-by-step: If 4x - 9 = 23, what is the value of 2x + 5? End with 'Answer: <number>'.", "expected": "21"},
    {"task": "reasoning", "prompt": "Solve step-by-step: A store discounts a $120 jacket by 25%, and then applies a 10% sales tax on the discounted price. What is the final price in dollars? End with 'Answer: <number>'.", "expected": "99"},
    {"task": "reasoning", "prompt": "Solve step-by-step: In a class of 40 students, 60% passed math and 75% of those who passed math also passed physics. How many students passed both? End with 'Answer: <number>'.", "expected": "18"},

    # --- Coding (4) ---
    {"task": "coding", "prompt": "Write a Python function named `is_palindrome(s)` that returns True if string s reads the same forwards and backwards (case-insensitive), else False.", "expected": "def is_palindrome"},
    {"task": "coding", "prompt": "Write a Python function named `two_sum(nums, target)` that returns the indices of two numbers in `nums` adding up to `target` using a dictionary.", "expected": "def two_sum"},
    {"task": "coding", "prompt": "Write a SQL query to select `department` and `COUNT(*)` from an `employees` table where `salary > 80000`, grouped by `department`.", "expected": "group by"},
    {"task": "coding", "prompt": "Write a Python function `binary_search(arr, x)` that returns the index of `x` in sorted list `arr` or -1 if not found.", "expected": "def binary_search"},
]


def evaluate_response(response_text: str, expected_substring: str) -> int:
    return 1 if expected_substring.lower() in response_text.lower() else 0


def run_profiling():
    client = UnifiedLLMClient()
    extractor = QueryFeatureExtractor()
    rows = []

    print(f"Profiling {len(CALIBRATION_DATASET)} queries across 3 models (48 total evaluations)...")
    for idx, item in enumerate(CALIBRATION_DATASET):
        feat = extractor.extract(item["prompt"], task_type_override=item["task"])
        for tier in ["model_a", "model_b", "model_c"]:
            res = client.generate(tier, item["prompt"], max_tokens=256)
            correct = evaluate_response(res["response"], item["expected"])
            rows.append(
                {
                    "query_id": idx,
                    "tier": tier,
                    "model_id": res["model_id"],
                    "task_type": feat.task_type,
                    "est_input_tokens": feat.est_input_tokens,
                    "est_output_tokens": feat.est_output_tokens,
                    "complexity_score": feat.complexity_score,
                    "latency_sec": res["latency_sec"],
                    "simulated_cost": res["simulated_cost"],
                    "is_correct": correct,
                }
            )
            if not res["from_cache"]:
                time.sleep(1.2)

    out_path = Path("data/profiling_logs.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    print("\n--- Calibration Summary Saved to data/profiling_logs.csv ---")
    summary = df.groupby(["tier", "model_id"]).agg(
        avg_latency=("latency_sec", "mean"),
        avg_cost=("simulated_cost", "mean"),
        accuracy=("is_correct", "mean"),
    )
    print(summary.round(4))


if __name__ == "__main__":
    run_profiling()
