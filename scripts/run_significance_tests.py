#!/usr/bin/env python
"""
Paired significance tests for ECO-CrisisPrompt against LLM prompt baselines.

The script uses saved per-sample prediction JSONL files and aligns examples by
sample id. It reports paired bootstrap confidence intervals and p-values for
the metrics used in the paper narrative:
  - macro-F1 and critical recall for humanitarian tasks
  - F1 and recall for informativeness
It also reports McNemar tests for paired accuracy.
"""

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import compute_binary_metrics, compute_metrics
from src.prompts.templates import HUMANITARIAN_LABELS
from src.utils.io import ensure_dir, read_jsonl, write_json


PROJECT_ROOT = Path(__file__).resolve().parent.parent


PREDICTION_PATHS = {
    "ECO-CrisisPrompt": {
        "humaid_standard": "outputs/runs/eco_crisisprompt/eco_crisisprompt/humaid_standard_predictions.jsonl",
        "cb_humanitarian": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_humanitarian_predictions.jsonl",
        "cb_informativeness": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_informativeness_predictions.jsonl",
    },
    "zero_shot": {
        "humaid_standard": "outputs/runs/llm_baselines/humaid_standard_zero_shot_predictions.jsonl",
        "cb_humanitarian": "outputs/runs/llm_baselines/cb_humanitarian_zero_shot_predictions.jsonl",
        "cb_informativeness": "outputs/runs/llm_baselines/cb_informativeness_zero_shot_predictions.jsonl",
    },
    "event_context": {
        "humaid_standard": "outputs/runs/llm_baselines/humaid_standard_event_context_predictions.jsonl",
        "cb_humanitarian": "outputs/runs/llm_baselines/cb_humanitarian_event_context_predictions.jsonl",
        "cb_informativeness": "outputs/runs/llm_baselines/cb_informativeness_event_context_predictions.jsonl",
    },
    "event_context_few_shot": {
        "humaid_standard": "outputs/runs/llm_baselines/humaid_standard_event_context_few_shot_predictions.jsonl",
        "cb_humanitarian": "outputs/runs/llm_baselines/cb_humanitarian_event_context_few_shot_predictions.jsonl",
        "cb_informativeness": "outputs/runs/llm_baselines/cb_informativeness_event_context_few_shot_predictions.jsonl",
    },
    "ProTeGi": {
        "humaid_standard": "outputs/runs/prompt_optimization/protegi/humaid_standard_predictions.jsonl",
        "cb_humanitarian": "outputs/runs/prompt_optimization/protegi/cb_humanitarian_predictions.jsonl",
        "cb_informativeness": "outputs/runs/prompt_optimization/protegi/cb_informativeness_predictions.jsonl",
    },
    "IDAP-APE": {
        "humaid_standard": "outputs/runs/prompt_optimization/idap_ape/humaid_standard_predictions.jsonl",
        "cb_humanitarian": "outputs/runs/prompt_optimization/idap_ape/cb_humanitarian_predictions.jsonl",
        "cb_informativeness": "outputs/runs/prompt_optimization/idap_ape/cb_informativeness_predictions.jsonl",
    },
}


def load_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = {}
    for row in read_jsonl(str(path)):
        sample_id = row.get("id")
        if sample_id:
            rows[sample_id] = row
    return rows


def aligned_rows(
    method_a: str,
    method_b: str,
    task: str,
) -> Tuple[List[str], List[str], List[str]]:
    path_a = PROJECT_ROOT / PREDICTION_PATHS[method_a][task]
    path_b = PROJECT_ROOT / PREDICTION_PATHS[method_b][task]
    rows_a = load_predictions(path_a)
    rows_b = load_predictions(path_b)
    common_ids = sorted(set(rows_a) & set(rows_b))
    y_true = [rows_a[i].get("gold_label") for i in common_ids]
    y_a = [rows_a[i].get("pred_label", rows_a[i].get("label")) for i in common_ids]
    y_b = [rows_b[i].get("pred_label", rows_b[i].get("label")) for i in common_ids]
    return y_true, y_a, y_b


def metric_value(task: str, metric: str, y_true: List[str], y_pred: List[str]) -> float:
    if task == "cb_informativeness":
        metrics = compute_binary_metrics(y_true, y_pred, positive_label="informative")
    else:
        metrics = compute_metrics(y_true, y_pred, labels=HUMANITARIAN_LABELS)
    return float(metrics.get(metric, 0.0))


def bootstrap_difference(
    y_true: List[str],
    y_a: List[str],
    y_b: List[str],
    task: str,
    metric: str,
    n_boot: int,
    seed: int,
) -> Dict[str, float]:
    rng = random.Random(seed)
    n = len(y_true)
    observed = metric_value(task, metric, y_true, y_a) - metric_value(task, metric, y_true, y_b)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idx]
        ya = [y_a[i] for i in idx]
        yb = [y_b[i] for i in idx]
        diffs.append(metric_value(task, metric, yt, ya) - metric_value(task, metric, yt, yb))
    diffs.sort()
    lo_idx = max(0, int(0.025 * n_boot) - 1)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    p_le_zero = sum(1 for d in diffs if d <= 0.0) / n_boot
    p_ge_zero = sum(1 for d in diffs if d >= 0.0) / n_boot
    p_two_sided = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))
    return {
        "observed_diff": observed,
        "ci_low": diffs[lo_idx],
        "ci_high": diffs[hi_idx],
        "bootstrap_p_two_sided": p_two_sided,
    }


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def mcnemar(y_true: List[str], y_a: List[str], y_b: List[str]) -> Dict[str, float]:
    b = 0  # A correct, B wrong
    c = 0  # A wrong, B correct
    for yt, ya, yb in zip(y_true, y_a, y_b):
        a_ok = ya == yt
        b_ok = yb == yt
        if a_ok and not b_ok:
            b += 1
        elif b_ok and not a_ok:
            c += 1
    if b + c == 0:
        chi2 = 0.0
        p_value = 1.0
    else:
        chi2 = (abs(b - c) - 1.0) ** 2 / (b + c)
        p_value = 2.0 * (1.0 - normal_cdf(math.sqrt(chi2)))
        p_value = max(0.0, min(1.0, p_value))
    return {"mcnemar_b": b, "mcnemar_c": c, "mcnemar_chi2": chi2, "mcnemar_p": p_value}


def write_table(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(str(path.parent))
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def main() -> int:
    parser = argparse.ArgumentParser(description="Run paired significance tests")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    comparisons = [
        ("humaid_standard", "critical_recall_macro", "zero_shot"),
        ("humaid_standard", "critical_recall_macro", "IDAP-APE"),
        ("humaid_standard", "critical_recall_macro", "ProTeGi"),
        ("humaid_standard", "macro_f1", "zero_shot"),
        ("cb_humanitarian", "critical_recall_macro", "zero_shot"),
        ("cb_humanitarian", "critical_recall_macro", "event_context"),
        ("cb_humanitarian", "critical_recall_macro", "IDAP-APE"),
        ("cb_humanitarian", "macro_f1", "zero_shot"),
        ("cb_informativeness", "f1", "zero_shot"),
        ("cb_informativeness", "f1", "event_context_few_shot"),
        ("cb_informativeness", "f1", "IDAP-APE"),
        ("cb_informativeness", "f1", "ProTeGi"),
        ("cb_informativeness", "recall", "zero_shot"),
    ]

    rows: List[Dict[str, Any]] = []
    for task, metric, baseline in comparisons:
        y_true, y_eco, y_base = aligned_rows("ECO-CrisisPrompt", baseline, task)
        if not y_true:
            print(f"Skipping {task}/{baseline}: no aligned predictions")
            continue
        eco_score = metric_value(task, metric, y_true, y_eco)
        base_score = metric_value(task, metric, y_true, y_base)
        boot = bootstrap_difference(
            y_true,
            y_eco,
            y_base,
            task,
            metric,
            n_boot=args.n_bootstrap,
            seed=args.seed,
        )
        mc = mcnemar(y_true, y_eco, y_base)
        row = {
            "task": task,
            "metric": metric,
            "method": "ECO-CrisisPrompt",
            "baseline": baseline,
            "n_common": len(y_true),
            "method_score": eco_score,
            "baseline_score": base_score,
            **boot,
            **mc,
        }
        rows.append(row)
        print(
            f"{task} {metric}: ECO={eco_score:.4f}, {baseline}={base_score:.4f}, "
            f"diff={boot['observed_diff']:.4f}, p={boot['bootstrap_p_two_sided']:.4f}"
        )

    table_path = PROJECT_ROOT / "outputs/tables/table_significance_tests.csv"
    json_path = PROJECT_ROOT / "outputs/stats/significance_tests.json"
    write_table(table_path, rows)
    write_json(str(json_path), rows)
    print(f"\nSignificance table -> {table_path}")
    print(f"Significance JSON -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
