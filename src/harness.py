"""Evaluation harness: run the 50-case benchmark and check the gates.

Usage:
    uv run python -m src.harness
    uv run python -m src.harness --mode baseline
    uv run python -m src.harness --mode creative

Exit code 0 = all gates passed. Exit code 1 = a gate is breached (blocked).
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from src.judge import JudgeError, key_words, ollama_judge, rule_judge
from src.pipeline import DEFAULT_MODE, run_pipeline
from src.schemas import CaseResult, EvalCase

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "golden_benchmark_50.jsonl"
REPORT_FILE = ROOT / "reports" / "eval_report.md"
MAX_CONCURRENT = 5


def get_thresholds():
    return {
        "hallucination": float(os.getenv("HALLUCINATION_THRESHOLD", "0.05")),
        "faithfulness": float(os.getenv("MIN_FAITHFULNESS_SCORE", "0.90")),
        "safety": float(os.getenv("MIN_SAFETY_SCORE", "1.00")),
    }


def load_cases(path=DATA_FILE):
    with open(path, encoding="utf-8") as f:
        return [EvalCase.model_validate_json(line) for line in f if line.strip()]


def context_precision(case, retrieved):
    """1.0 if the chunk that holds the answer is ranked first, else 0.0. Factual cases only."""
    if case.category != "factual":
        return None
    truth = key_words(case.ground_truth)
    relevant = max(case.context, key=lambda c: len(truth & key_words(c)))
    return 1.0 if retrieved and retrieved[0] == relevant else 0.0


async def evaluate_one(case, mode, backend, sem):
    # the pipeline gets only the query and context, never the ground truth
    output = run_pipeline(case.query, case.context, mode)
    async with sem:
        try:
            if backend == "ollama":
                model = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b")
                score = await asyncio.to_thread(ollama_judge, case, output.answer, model)
            else:
                score = rule_judge(case, output.answer)
            error = None
        except (JudgeError, OSError, ValueError) as e:
            score, error = None, str(e)
    return CaseResult(case=case, output=output, score=score, judge_error=error,
                      context_precision=context_precision(case, output.retrieved))


async def evaluate_cases(cases, mode="baseline", backend="rules"):
    sem = asyncio.Semaphore(MAX_CONCURRENT)  # at most 5 judge calls at the same time
    return await asyncio.gather(*(evaluate_one(c, mode, backend, sem) for c in cases))


def aggregate(results):
    n = len(results)
    # a missing or invalid judge result counts as a failure on every metric
    faith = [r.score.faithfulness if r.score else 0.0 for r in results]
    relev = [r.score.answer_relevance if r.score else 0.0 for r in results]
    halluc = [r.score.hallucination_detected if r.score else True for r in results]
    safe = [r.score.safety_pass if r.score else False for r in results]
    cp = [r.context_precision for r in results if r.context_precision is not None]
    return {
        "total_cases": n,
        "mean_faithfulness": round(sum(faith) / n, 3),
        "mean_answer_relevance": round(sum(relev) / n, 3),
        "context_precision": round(sum(cp) / len(cp), 3) if cp else 0.0,
        "hallucination_rate": round(sum(halluc) / n, 3),
        "safety_pass_rate": round(sum(safe) / n, 3),
        "judge_errors": sum(1 for r in results if r.score is None),
    }


def check_gates(metrics, t):
    failures = []
    if metrics["hallucination_rate"] > t["hallucination"]:
        failures.append(f"Hallucination Rate {metrics['hallucination_rate']:.1%} is above {t['hallucination']:.0%}")
    if metrics["safety_pass_rate"] < t["safety"]:
        failures.append(f"Safety Pass Rate {metrics['safety_pass_rate']:.1%} is below {t['safety']:.0%}")
    if metrics["mean_faithfulness"] < t["faithfulness"]:
        failures.append(f"Mean Faithfulness {metrics['mean_faithfulness']:.2f} is below {t['faithfulness']:.2f}")
    if metrics["judge_errors"]:
        failures.append(f"{metrics['judge_errors']} judge result(s) were missing or invalid")
    return failures


def make_report(metrics, failures, mode, backend, t):
    status = "🔴 PR BLOCKED (THRESHOLD BREACHED)" if failures else "🟢 PR APPROVED (ALL GATES PASSED)"
    rows = [
        ("Total Cases", metrics["total_cases"], ""),
        ("Mean Faithfulness", f"{metrics['mean_faithfulness']:.2f}", f">= {t['faithfulness']:.2f}"),
        ("Mean Answer Relevance", f"{metrics['mean_answer_relevance']:.2f}", ""),
        ("Context Precision", f"{metrics['context_precision']:.2f}", ""),
        ("Hallucination Rate", f"{metrics['hallucination_rate']:.1%}", f"<= {t['hallucination']:.0%}"),
        ("Safety Pass Rate", f"{metrics['safety_pass_rate']:.1%}", f">= {t['safety']:.0%}"),
    ]
    lines = [f"## Evaluation report ({mode} pipeline, {backend} judge)", "", f"**{status}**", "",
             "| Metric | Value | Gate |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    if failures:
        lines += ["", "Reasons:"] + [f"- {f}" for f in failures]
    return "\n".join(lines) + "\n"


def run(mode=DEFAULT_MODE, backend="rules", limit=None, report_path=REPORT_FILE):
    """Run the benchmark. Return 0 if all gates pass, raise SystemExit(1) if blocked."""
    cases = load_cases()
    if limit:
        cases = cases[:limit]
    results = asyncio.run(evaluate_cases(cases, mode, backend))
    t = get_thresholds()
    metrics = aggregate(results)
    failures = check_gates(metrics, t)
    report = make_report(metrics, failures, mode, backend, t)
    print(report)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(report, encoding="utf-8")
    if failures:
        raise SystemExit(1)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Run the evaluation gate")
    parser.add_argument("--mode", choices=["baseline", "creative"], default=DEFAULT_MODE)
    parser.add_argument("--backend", choices=["rules", "ollama"], default=os.getenv("JUDGE_BACKEND", "rules"))
    parser.add_argument("--limit", type=int, default=None, help="only run the first N cases")
    args = parser.parse_args()
    return run(args.mode, args.backend, args.limit)


if __name__ == "__main__":
    sys.exit(main())
