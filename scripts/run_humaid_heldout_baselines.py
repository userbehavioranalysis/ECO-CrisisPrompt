#!/usr/bin/env python
"""
Run LLM prompt baselines on the exact HumAID held-out samples already used by
the ECO frozen-component stress test.

The script reads sample IDs from outputs/runs/eco_heldout/*_predictions.jsonl,
loads the full text from outputs/samples, and evaluates selected prompt
baselines on the same samples. It also produces event-level, pooled, and paired
bootstrap comparison tables against ECO.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CrisisSample
from src.evaluation.metrics import compute_metrics
from src.prompts.parser import compute_parse_stats, parse_llm_output
from src.prompts.templates import (
    HUMANITARIAN_LABELS,
    build_event_context_prompt_full,
    build_few_shot_prompt,
    build_zero_shot_prompt,
    select_few_shot_examples,
)
from src.utils.cost import LLMClient
from src.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_samples_by_id(paths: Iterable[Path]) -> Dict[str, CrisisSample]:
    samples: Dict[str, CrisisSample] = {}
    for path in paths:
        for row in read_jsonl(str(path)):
            sample = CrisisSample(**row)
            samples[sample.id] = sample
    return samples


def load_split(path: Path) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_aligned_ids(eco_dir: Path, event_name: str) -> List[str]:
    path = eco_dir / f"{event_name}_predictions.jsonl"
    rows = read_jsonl(str(path))
    return [row["id"] for row in rows]


def infer_event_names(eco_dir: Path) -> List[str]:
    return sorted(p.name.replace("_predictions.jsonl", "") for p in eco_dir.glob("*_predictions.jsonl"))


def take_train_samples(
    ids: List[str],
    samples_by_id: Dict[str, CrisisSample],
    max_train_pool: int,
    seed: int,
) -> List[CrisisSample]:
    samples = [samples_by_id[i] for i in ids if i in samples_by_id]
    if max_train_pool and len(samples) > max_train_pool:
        rng = random.Random(seed)
        samples = rng.sample(samples, max_train_pool)
    return samples


def build_prompt(
    strategy: str,
    sample: CrisisSample,
    few_shot_examples: List[CrisisSample],
) -> Tuple[str, str]:
    if strategy == "zero_shot":
        return build_zero_shot_prompt(sample.text, task="humanitarian")
    if strategy == "few_shot":
        return build_few_shot_prompt(
            sample.text,
            few_shot_examples,
            task="humanitarian",
        )
    if strategy == "event_context":
        return build_event_context_prompt_full(
            sample.text,
            task="humanitarian",
            event_name=sample.event,
            event_type=sample.event_type,
        )
    if strategy == "event_context_few_shot":
        return build_event_context_prompt_full(
            sample.text,
            task="humanitarian",
            event_name=sample.event,
            event_type=sample.event_type,
            examples=few_shot_examples,
        )
    raise ValueError(f"Unknown strategy: {strategy}")


def evaluate_predictions(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    y_true = [row["gold_label"] for row in rows]
    y_pred = [row["pred_label"] for row in rows]
    metrics = compute_metrics(y_true, y_pred, labels=HUMANITARIAN_LABELS)
    metrics["parse_stats"] = compute_parse_stats(rows)
    return metrics


def run_event_strategy(
    client: LLMClient,
    strategy: str,
    event_name: str,
    samples: List[CrisisSample],
    few_shot_examples: List[CrisisSample],
    use_cache: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx, sample in enumerate(samples, 1):
        system, user = build_prompt(strategy, sample, few_shot_examples)
        try:
            response, _ = client.chat(system, user, use_cache=use_cache)
            parsed = parse_llm_output(response, HUMANITARIAN_LABELS)
        except Exception as exc:
            parsed = {
                "label": "error",
                "confidence": 0.0,
                "uncertain": True,
                "rationale": f"API error: {str(exc)[:180]}",
                "parse_success": False,
                "raw_output": "",
            }

        row = {
            "id": sample.id,
            "event": event_name,
            "gold_label": sample.label,
            "pred_label": parsed.get("label", "error"),
            "label": parsed.get("label", "error"),
            "confidence": parsed.get("confidence", 0.0),
            "uncertain": parsed.get("uncertain", True),
            "rationale": parsed.get("rationale", ""),
            "parse_success": parsed.get("parse_success", False),
            "raw_output": parsed.get("raw_output", ""),
            "strategy": strategy,
        }
        rows.append(row)
        if idx % 25 == 0:
            print(f"      {strategy} {event_name}: {idx}/{len(samples)}")

    return rows, evaluate_predictions(rows)


def write_tsv(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(str(path.parent))
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def metric_value(y_true: List[str], y_pred: List[str], metric: str) -> float:
    metrics = compute_metrics(y_true, y_pred, labels=HUMANITARIAN_LABELS)
    return float(metrics[metric])


def paired_bootstrap(
    y_true: List[str],
    y_method: List[str],
    y_baseline: List[str],
    metric: str,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    observed = metric_value(y_true, y_method, metric) - metric_value(y_true, y_baseline, metric)
    diffs = []
    y_true_arr = np.array(y_true)
    y_method_arr = np.array(y_method)
    y_baseline_arr = np.array(y_baseline)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diff = metric_value(
            y_true_arr[idx].tolist(),
            y_method_arr[idx].tolist(),
            metric,
        ) - metric_value(
            y_true_arr[idx].tolist(),
            y_baseline_arr[idx].tolist(),
            metric,
        )
        diffs.append(diff)

    diffs_arr = np.array(diffs)
    p_two_sided = 2 * min(float(np.mean(diffs_arr <= 0)), float(np.mean(diffs_arr >= 0)))
    p_two_sided = min(1.0, p_two_sided)
    return {
        "metric": metric,
        "observed_diff": observed,
        "ci_low": float(np.percentile(diffs_arr, 2.5)),
        "ci_high": float(np.percentile(diffs_arr, 97.5)),
        "bootstrap_p_two_sided": p_two_sided,
        "n_common": n,
        "n_bootstrap": n_bootstrap,
    }


def load_prediction_rows(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        rows.extend(read_jsonl(str(path)))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run aligned HumAID held-out LLM baselines")
    parser.add_argument("--model", default="qwen3.5:27b")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["zero_shot", "event_context", "event_context_few_shot"],
        choices=["zero_shot", "few_shot", "event_context", "event_context_few_shot"],
    )
    parser.add_argument("--events", nargs="*", default=None)
    parser.add_argument("--few-shot-k", type=int, default=5)
    parser.add_argument("--max-train-pool", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eco-dir", default="outputs/runs/eco_heldout")
    parser.add_argument("--output-dir", default="outputs/runs/humaid_heldout_baselines")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set.")
        return 1

    eco_dir = PROJECT_ROOT / args.eco_dir
    out_dir = PROJECT_ROOT / args.output_dir
    ensure_dir(str(out_dir))

    sample_paths = [
        PROJECT_ROOT / "outputs/samples/humaid_train.jsonl",
        PROJECT_ROOT / "outputs/samples/humaid_dev.jsonl",
        PROJECT_ROOT / "outputs/samples/humaid_test.jsonl",
    ]
    samples_by_id = load_samples_by_id(sample_paths)

    event_names = args.events or infer_event_names(eco_dir)
    if not event_names:
        print(f"No ECO held-out prediction files found under {eco_dir}")
        return 1

    split_dir = PROJECT_ROOT / "outputs/splits/humaid_leave_one_event"
    client = LLMClient(
        model=args.model,
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=0.0,
        cache_dir=str(PROJECT_ROOT / "outputs/cache"),
    )
    use_cache = not args.no_cache

    event_rows: List[Dict[str, Any]] = []
    pooled_rows: List[Dict[str, Any]] = []

    for strategy in args.strategies:
        print(f"\n=== Strategy: {strategy} ===")
        strategy_dir = out_dir / strategy
        ensure_dir(str(strategy_dir))

        for event_name in event_names:
            aligned_ids = load_aligned_ids(eco_dir, event_name)
            samples = [samples_by_id[i] for i in aligned_ids if i in samples_by_id]
            if len(samples) != len(aligned_ids):
                print(f"  WARNING: {event_name}: loaded {len(samples)} of {len(aligned_ids)} aligned samples")

            split = load_split(split_dir / f"holdout_{event_name}.json")
            train_pool = take_train_samples(
                split.get("train", []),
                samples_by_id,
                args.max_train_pool,
                args.seed,
            )
            few_shot_examples = (
                select_few_shot_examples(train_pool, k=args.few_shot_k, seed=args.seed)
                if "few_shot" in strategy
                else []
            )

            pred_path = strategy_dir / f"{event_name}_predictions.jsonl"
            metrics_path = strategy_dir / f"{event_name}_metrics.json"
            t0 = time.time()
            if pred_path.exists() and metrics_path.exists() and not args.force:
                print(f"  Reusing {strategy}/{event_name}")
                rows = read_jsonl(str(pred_path))
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                elapsed = 0.0
            else:
                print(f"  Running {strategy}/{event_name}: {len(samples)} samples")
                rows, metrics = run_event_strategy(
                    client,
                    strategy,
                    event_name,
                    samples,
                    few_shot_examples,
                    use_cache=use_cache,
                )
                elapsed = time.time() - t0
                write_jsonl(str(pred_path), rows)
                write_json(str(metrics_path), metrics)

            parse_rate = metrics["parse_stats"].get("parse_success_rate")
            event_row = {
                "method": strategy,
                "event": event_name,
                "model": args.model,
                "test_samples": len(rows),
                "macro_f1": metrics.get("macro_f1"),
                "accuracy": metrics.get("accuracy"),
                "critical_recall_macro": metrics.get("critical_recall_macro"),
                "critical_recall_weighted": metrics.get("critical_recall_weighted"),
                "critical_recall_worst": metrics.get("critical_recall_worst"),
                "parse_success_rate": parse_rate,
                "elapsed_s": round(elapsed, 1),
            }
            event_rows.append(event_row)
            print(
                f"    MF1={event_row['macro_f1']:.4f}, "
                f"CritR={event_row['critical_recall_macro']:.4f}, "
                f"ParseOK={parse_rate:.1%}"
            )

        strategy_paths = [strategy_dir / f"{event}_predictions.jsonl" for event in event_names]
        strategy_all_rows = load_prediction_rows(strategy_paths)
        pooled_metrics = evaluate_predictions(strategy_all_rows)
        pooled_row = {
            "method": strategy,
            "event": "POOLED_ALL",
            "model": args.model,
            "test_samples": len(strategy_all_rows),
            "macro_f1": pooled_metrics.get("macro_f1"),
            "accuracy": pooled_metrics.get("accuracy"),
            "critical_recall_macro": pooled_metrics.get("critical_recall_macro"),
            "critical_recall_weighted": pooled_metrics.get("critical_recall_weighted"),
            "critical_recall_worst": pooled_metrics.get("critical_recall_worst"),
            "parse_success_rate": pooled_metrics["parse_stats"].get("parse_success_rate"),
            "elapsed_s": "",
        }
        pooled_rows.append(pooled_row)

        strategy_event_rows = [r for r in event_rows if r["method"] == strategy]
        avg_row = {
            "method": strategy,
            "event": "AVERAGE_EVENT",
            "model": args.model,
            "test_samples": sum(int(r["test_samples"]) for r in strategy_event_rows),
            "elapsed_s": sum(float(r["elapsed_s"]) for r in strategy_event_rows),
        }
        for key in [
            "macro_f1",
            "accuracy",
            "critical_recall_macro",
            "critical_recall_weighted",
            "critical_recall_worst",
            "parse_success_rate",
        ]:
            avg_row[key] = sum(float(r[key]) for r in strategy_event_rows) / len(strategy_event_rows)
        pooled_rows.append(avg_row)

    tables_dir = PROJECT_ROOT / "outputs/tables"
    write_tsv(tables_dir / "table_humaid_heldout_aligned_baselines.csv", event_rows + pooled_rows)

    # ECO-vs-baseline comparison and paired bootstrap on pooled aligned samples.
    eco_rows = load_prediction_rows(eco_dir / f"{event}_predictions.jsonl" for event in event_names)
    eco_by_id = {row["id"]: row for row in eco_rows}
    comparison_rows: List[Dict[str, Any]] = []
    significance_rows: List[Dict[str, Any]] = []

    eco_metrics = evaluate_predictions(eco_rows)
    comparison_rows.append({
        "method": "ECO-CrisisPrompt",
        "event": "POOLED_ALL",
        "model": args.model,
        "test_samples": len(eco_rows),
        "macro_f1": eco_metrics.get("macro_f1"),
        "accuracy": eco_metrics.get("accuracy"),
        "critical_recall_macro": eco_metrics.get("critical_recall_macro"),
        "critical_recall_weighted": eco_metrics.get("critical_recall_weighted"),
        "critical_recall_worst": eco_metrics.get("critical_recall_worst"),
        "parse_success_rate": eco_metrics["parse_stats"].get("parse_success_rate"),
    })
    comparison_rows.extend(pooled_rows)

    for strategy in args.strategies:
        baseline_rows = load_prediction_rows(out_dir / strategy / f"{event}_predictions.jsonl" for event in event_names)
        baseline_by_id = {row["id"]: row for row in baseline_rows}
        common_ids = sorted(set(eco_by_id) & set(baseline_by_id))
        y_true = [eco_by_id[i]["gold_label"] for i in common_ids]
        y_eco = [eco_by_id[i]["pred_label"] for i in common_ids]
        y_base = [baseline_by_id[i]["pred_label"] for i in common_ids]
        for metric in ["macro_f1", "critical_recall_macro"]:
            row = paired_bootstrap(
                y_true,
                y_eco,
                y_base,
                metric=metric,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            )
            row.update({
                "method": "ECO-CrisisPrompt",
                "baseline": strategy,
                "method_score": metric_value(y_true, y_eco, metric),
                "baseline_score": metric_value(y_true, y_base, metric),
            })
            significance_rows.append(row)

    write_tsv(tables_dir / "table_humaid_heldout_aligned_comparison.csv", comparison_rows)
    write_tsv(tables_dir / "table_humaid_heldout_aligned_significance.csv", significance_rows)

    print(f"\nEvent baselines -> {tables_dir / 'table_humaid_heldout_aligned_baselines.csv'}")
    print(f"Comparison -> {tables_dir / 'table_humaid_heldout_aligned_comparison.csv'}")
    print(f"Significance -> {tables_dir / 'table_humaid_heldout_aligned_significance.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
