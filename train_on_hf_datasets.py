import csv
import re
import time
from pathlib import Path
import yaml
from datasets import load_dataset

from src.client import UnifiedLLMClient
from src.features import FeatureExtractor
from src.predictors import MultiObjectivePredictors


def load_real_world_samples(per_category: int = 8):
    """Loads authentic human prompts & ground-truth verifiers from Hugging Face datasets."""
    samples = []

    print("1/4 Fetching TriviaQA (factual)...")
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation", streaming=True)
    for row in tqa.take(per_category):
        aliases = row["answer"]["aliases"]
        samples.append({
            "task_type": "factual",
            "prompt": row["question"].strip(),
            "check_fn": lambda out, al=aliases: any(a.lower() in out.lower() for a in al if len(a) > 1),
        })

    print("2/4 Fetching SAMSum (summarization)...")
    samsum = load_dataset("knkarthick/samsum", split="test", streaming=True)
    for row in samsum.take(per_category):
        ref_words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", row["summary"])}
        prompt = f"Summarize the following conversation in 1-2 sentences:\n\n{row['dialogue']}"
        samples.append({
            "task_type": "summarization",
            "prompt": prompt,
            "check_fn": lambda out, rw=ref_words: len(rw & {w.lower() for w in re.findall(r"[A-Za-z]{4,}", out)}) >= max(1, len(rw) // 4),
        })

    print("3/4 Fetching GSM8K (reasoning)...")
    gsm = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
    for row in gsm.take(per_category):
        gold_num = row["answer"].split("####")[-1].strip().replace(",", "")
        samples.append({
            "task_type": "reasoning",
            "prompt": f"Solve step by step and give the final number:\n{row['question']}",
            "check_fn": lambda out, g=gold_num: g in out.replace(",", ""),
        })

    print("4/4 Fetching MBPP (coding)...")
    mbpp = load_dataset("google-research-datasets/mbpp", split="test", streaming=True)
    for row in mbpp.take(per_category):
        tests = row["test_list"]
        prompt = f"Write only valid Python code (no markdown fences) for this task:\n{row['text']}\nExample assertion: {tests[0]}"
        def _check_code(out: str, test_cases=tests) -> bool:
            code = re.sub(r"```(?:python)?|```", "", out).strip()
            ns = {}
            try:
                exec(code, ns)
                for t in test_cases:
                    exec(t, ns)
                return True
            except Exception:
                return False
        samples.append({
            "task_type": "coding",
            "prompt": prompt,
            "check_fn": _check_code,
        })

    return samples


def main():
    with open("configs/models.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    client = UnifiedLLMClient()
    extractor = FeatureExtractor()
    samples = load_real_world_samples(per_category=8)  # 32 real prompts x 3 models = 96 empirical rows

    out_csv = Path("data/profiling_logs.csv")
    rows = []
    idx = 1

    print(f"\nProfiling {len(samples)} real-world prompts across {len(cfg['models'])} Groq models...")
    for item in samples:
        feats = extractor.extract(item["prompt"])
        for tier, m_cfg in cfg["models"].items():
            model_id = m_cfg["model_id"]
            res = client.generate(
                tier=tier,
                prompt=item["prompt"],
                max_tokens=300,
            )
            is_correct = 1 if item["check_fn"](res["response"]) else 0
            rows.append([
                f"hf_{idx}",
                tier,
                model_id,
                item["task_type"],
                int(feats.est_input_tokens),
                int(res.get("completion_tokens", 100)),
                round(float(feats.complexity_score), 4),
                round(float(res["latency_sec"]), 4),
                round(float(res["simulated_cost"]), 6),
                is_correct,
            ])
            idx += 1
            time.sleep(0.15)

    # Backup original synthetic profiling_logs.csv before replacing
    if out_csv.exists():
        backup = Path("data/profiling_logs_synthetic_backup.csv")
        if not backup.exists():
            out_csv.replace(backup)

    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "query_id", "tier", "model_id", "task_type",
            "est_input_tokens", "est_output_tokens", "complexity_score",
            "latency_sec", "simulated_cost", "is_correct"
        ])
        writer.writerows(rows)

    print(f"[OK] Saved {len(rows)} real-world rows to {out_csv}.")
    MultiObjectivePredictors(logs_path=str(out_csv))
    print("[OK] Retrained Ridge and LogisticRegression predictors on real-world Hugging Face data.")


if __name__ == "__main__":
    main()
