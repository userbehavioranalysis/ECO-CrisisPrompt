#!/usr/bin/env python
"""
Phase D: LLM Prompt Baselines

Runs zero-shot, few-shot, and event-context LLM prompts on:
    1. HumAID standard split
    2. CrisisBench humanitarian
    3. CrisisBench informativeness

Features:
    - Structured JSON output with parse validation
    - SQLite-based response caching
    - Token counting and cost estimation
    - Invalid JSON rate tracking
    - Configurable sample size for cost control

Usage:
    # Set API key first:
    # $env:OPENAI_API_KEY = "sk-..."
    # $env:OPENAI_BASE_URL = "https://api.openai.com/v1"  # optional

    python scripts/run_llm_baselines.py --strategies zero_shot few_shot event_context \
        --model gpt-4o-mini --max-samples 200 --tasks humaid_standard

Outputs:
    outputs/runs/llm_baselines/*.jsonl
    outputs/tables/table_llm_baselines.csv
    outputs/stats/llm_invalid_json_rate.csv
    outputs/stats/llm_cost_summary.csv
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CrisisSample
from src.prompts.templates import (
    build_zero_shot_prompt,
    build_few_shot_prompt,
    build_event_context_prompt_full,
    select_few_shot_examples,
    HUMANITARIAN_LABELS,
    INFORMATIVENESS_LABELS,
)
from src.prompts.parser import parse_llm_output, compute_parse_stats
from src.utils.cost import LLMClient, count_tokens
from src.evaluation.metrics import compute_metrics, compute_binary_metrics
from src.utils.io import read_jsonl, write_jsonl, write_json, write_csv, ensure_dir
from src.utils.logging import ExperimentLogger


# ─── Helpers ──────────────────────────────────────────────────

def load_samples(filepath: str, max_samples: Optional[int] = None) -> List[CrisisSample]:
    """Load CrisisSample objects with optional cap."""
    samples = []
    for d in read_jsonl(filepath):
        try:
            samples.append(CrisisSample(**d))
        except Exception:
            pass
        if max_samples and len(samples) >= max_samples:
            break
    return samples


def run_strategy(
    client: LLMClient,
    strategy: str,
    task: str,
    train_samples: List[CrisisSample],
    test_samples: List[CrisisSample],
    few_shot_k: int = 3,
    use_cache: bool = True,
) -> Tuple[List[Dict], Dict[str, Any]]:
    """
    Run a prompt strategy on test samples.

    Returns (per_sample_results, aggregate_stats).
    """
    is_binary = (task == "cb_informativeness")
    allowed_labels = INFORMATIVENESS_LABELS if is_binary else HUMANITARIAN_LABELS

    # Pre-select few-shot examples (same for all test samples in this run)
    few_shot_examples = select_few_shot_examples(train_samples, k=few_shot_k) if train_samples else []

    per_sample = []
    y_true = []
    y_pred = []

    for i, sample in enumerate(test_samples):
        event_name = sample.event
        event_type = sample.event_type

        # Build prompt
        if strategy == "zero_shot":
            system, user = build_zero_shot_prompt(
                sample.text, task="informativeness" if is_binary else "humanitarian",
            )
        elif strategy == "few_shot":
            system, user = build_few_shot_prompt(
                sample.text, few_shot_examples,
                task="informativeness" if is_binary else "humanitarian",
            )
        elif strategy == "event_context":
            system, user = build_event_context_prompt_full(
                sample.text,
                task="informativeness" if is_binary else "humanitarian",
                event_name=event_name,
                event_type=event_type,
            )
        elif strategy == "event_context_few_shot":
            system, user = build_event_context_prompt_full(
                sample.text,
                task="informativeness" if is_binary else "humanitarian",
                event_name=event_name,
                event_type=event_type,
                examples=few_shot_examples,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Call LLM
        try:
            response_text, cost_record = client.chat(system, user, use_cache=use_cache)
        except Exception as e:
            # Record failure
            per_sample.append({
                "id": sample.id,
                "text": sample.text[:200],
                "gold_label": sample.label,
                "pred_label": "error",
                "confidence": 0.0,
                "uncertain": True,
                "rationale": f"API error: {str(e)[:200]}",
                "parse_success": False,
                "error": str(e)[:200],
            })
            y_true.append(sample.label)
            y_pred.append("error")
            continue

        # Parse output
        parsed = parse_llm_output(response_text, allowed_labels)
        parsed["id"] = sample.id
        parsed["text"] = sample.text[:200]  # truncated for storage
        parsed["gold_label"] = sample.label
        parsed["pred_label"] = parsed["label"]
        parsed["strategy"] = strategy
        parsed["event"] = event_name

        per_sample.append(parsed)
        y_true.append(sample.label)
        y_pred.append(parsed["label"])

        if (i + 1) % 50 == 0:
            print(f"    [{i+1}/{len(test_samples)}] Parse OK={parsed['parse_success']}, "
                  f"Cost so far: ${client.cost_summary.total_cost_usd:.4f}")

    # Compute metrics
    if is_binary:
        metrics = compute_binary_metrics(y_true, y_pred, positive_label="informative")
    else:
        metrics = compute_metrics(y_true, y_pred, labels=allowed_labels)

    # Parse stats
    parse_stats = compute_parse_stats(per_sample)

    # Cost summary
    cost = client.get_cost_summary()

    stats = {
        "strategy": strategy,
        "task": task,
        "num_samples": len(test_samples),
        "few_shot_k": few_shot_k if "few_shot" in strategy else 0,
        **metrics,
        "parse_stats": parse_stats,
        "cost": cost,
    }

    return per_sample, stats


def main():
    parser = argparse.ArgumentParser(description="Run LLM prompt baselines")
    parser.add_argument("--strategies", nargs="+",
                        default=["zero_shot", "few_shot", "event_context"],
                        help="Prompt strategies to run")
    parser.add_argument("--tasks", nargs="+",
                        default=["humaid_standard", "cb_humanitarian", "cb_informativeness"],
                        help="Tasks to run")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="LLM model name")
    parser.add_argument("--max-samples", type=int, default=500,
                        help="Max test samples per task")
    parser.add_argument("--few-shot-k", type=int, default=3,
                        help="Number of few-shot examples")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="LLM sampling temperature")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable response caching")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/runs/llm_baselines")
    parser.add_argument("--samples-dir", type=str,
                        default="outputs/samples")
    args = parser.parse_args()

    # Check API key
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        print("  Set it via: $env:OPENAI_API_KEY = 'sk-...'")
        print("  Or for DeepSeek: $env:OPENAI_API_KEY = 'sk-...'; $env:OPENAI_BASE_URL = 'https://api.deepseek.com/v1'")
        print("  To run with a local model, set model name and base_url accordingly.")
        print("  Exiting — no API calls will be made.")
        return 1

    project_root = Path(__file__).resolve().parent.parent
    samples_dir = project_root / args.samples_dir
    run_dir = project_root / args.output_dir
    ensure_dir(str(run_dir))

    log = ExperimentLogger(str(project_root / "outputs" / "stats"), "phase_d_llm")

    # Initialize client
    client = LLMClient(
        model=args.model,
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=args.temperature,
        cache_dir=str(project_root / "outputs" / "cache"),
    )
    print(f"LLM Client: model={args.model}, temperature={args.temperature}")
    print(f"Cache: {'ENABLED' if not args.no_cache else 'DISABLED'}")

    all_stats = []
    all_table_rows = []

    # ─── Task loop ────────────────────────────────────────────
    for task_name in args.tasks:
        print("\n" + "=" * 60)
        print(f"  TASK: {task_name}")
        print("=" * 60)

        # Load data
        if task_name == "humaid_standard":
            train_path = samples_dir / "humaid_train.jsonl"
            test_path = samples_dir / "humaid_test.jsonl"
            is_binary = False
        elif task_name == "cb_humanitarian":
            train_path = samples_dir / "crisisbench_humanitarian_train.jsonl"
            test_path = samples_dir / "crisisbench_humanitarian_test.jsonl"
            is_binary = False
        elif task_name == "cb_informativeness":
            train_path = samples_dir / "crisisbench_informativeness_train.jsonl"
            test_path = samples_dir / "crisisbench_informativeness_test.jsonl"
            is_binary = True
        else:
            print(f"  Unknown task: {task_name}, skipping")
            continue

        train_samples = load_samples(str(train_path), max_samples=500)  # for few-shot selection pool
        test_samples = load_samples(str(test_path), max_samples=args.max_samples)
        print(f"  Train pool: {len(train_samples)}, Test: {len(test_samples)}")

        for strategy in args.strategies:
            print(f"\n  Strategy: {strategy}")
            t0 = time.time()

            per_sample, stats = run_strategy(
                client, strategy, task_name,
                train_samples, test_samples,
                few_shot_k=args.few_shot_k,
                use_cache=not args.no_cache,
            )

            elapsed = time.time() - t0

            # Print summary
            if is_binary:
                print(f"    F1: {stats.get('f1', 'N/A'):.4f}, "
                      f"Parse OK: {stats['parse_stats']['parse_success_rate']:.1%}, "
                      f"Cost: ${stats['cost']['total_cost_usd']:.4f}, "
                      f"Time: {elapsed:.0f}s")
            else:
                print(f"    Macro-F1: {stats.get('macro_f1', 'N/A'):.4f}, "
                      f"CritR: {stats.get('critical_recall_macro', 'N/A'):.4f}, "
                      f"Parse OK: {stats['parse_stats']['parse_success_rate']:.1%}, "
                      f"Cost: ${stats['cost']['total_cost_usd']:.4f}, "
                      f"Time: {elapsed:.0f}s")

            all_stats.append(stats)

            # Save per-sample predictions
            pred_path = run_dir / f"{task_name}_{strategy}_predictions.jsonl"
            write_jsonl(str(pred_path), per_sample)
            print(f"    Predictions -> {pred_path}")

            # Save stats
            stats_path = run_dir / f"{task_name}_{strategy}_stats.json"
            write_json(str(stats_path), stats)

            # Build table row
            row = {
                "model": args.model,
                "strategy": strategy,
                "task": task_name,
                "num_samples": stats["num_samples"],
                "few_shot_k": stats.get("few_shot_k", 0),
                "parse_success_rate": stats["parse_stats"]["parse_success_rate"],
                "uncertain_rate": stats["parse_stats"]["uncertain_rate"],
                "total_cost_usd": stats["cost"]["total_cost_usd"],
                "total_tokens": stats["cost"]["total_tokens"],
                "total_calls": stats["cost"]["total_calls"],
                "cache_hit_rate": stats["cost"]["cache_hit_rate"],
            }
            if is_binary:
                row["f1"] = stats.get("f1")
                row["precision"] = stats.get("precision")
                row["recall"] = stats.get("recall")
                row["false_negative_rate"] = stats.get("false_negative_rate")
            else:
                row["macro_f1"] = stats.get("macro_f1")
                row["accuracy"] = stats.get("accuracy")
                row["critical_recall_macro"] = stats.get("critical_recall_macro")
            all_table_rows.append(row)

    # ─── Save summary tables ──────────────────────────────────
    tables_dir = project_root / "outputs" / "tables"
    stats_dir = project_root / "outputs" / "stats"
    ensure_dir(str(tables_dir))
    ensure_dir(str(stats_dir))

    # Main results table
    if all_table_rows:
        write_csv(str(tables_dir / "table_llm_baselines.csv"), all_table_rows)
        print(f"\n  Results table -> {tables_dir / 'table_llm_baselines.csv'}")

    # Invalid JSON rate summary
    json_rows = [
        {
            "strategy": s["strategy"],
            "task": s["task"],
            "parse_success_rate": s["parse_stats"]["parse_success_rate"],
            "uncertain_rate": s["parse_stats"]["uncertain_rate"],
            "total_samples": s["num_samples"],
        }
        for s in all_stats
    ]
    if json_rows:
        write_csv(str(stats_dir / "llm_invalid_json_rate.csv"), json_rows)

    # Cost summary
    cost_rows = [
        {
            "strategy": s["strategy"],
            "task": s["task"],
            "total_cost_usd": s["cost"]["total_cost_usd"],
            "total_tokens": s["cost"]["total_tokens"],
            "total_calls": s["cost"]["total_calls"],
            "cache_hit_rate": s["cost"]["cache_hit_rate"],
            "avg_tokens_per_call": s["cost"]["avg_tokens_per_call"],
        }
        for s in all_stats
    ]
    if cost_rows:
        write_csv(str(stats_dir / "llm_cost_summary.csv"), cost_rows)

    # Print final summary
    print("\n" + "=" * 60)
    print("  LLM BASELINES SUMMARY")
    print("=" * 60)
    for s in all_stats:
        strat = s["strategy"]
        task = s["task"]
        mf1 = s.get("macro_f1", s.get("f1", 0))
        parse_ok = s["parse_stats"]["parse_success_rate"]
        cost = s["cost"]["total_cost_usd"]
        print(f"  {strat:<22} {task:<25} F1={mf1:.4f}  ParseOK={parse_ok:.1%}  Cost=${cost:.4f}")

    total_cost = sum(s["cost"]["total_cost_usd"] for s in all_stats)
    print(f"\n  Total estimated cost: ${total_cost:.4f}")

    log.log_phase("phase_d", "completed",
                  model=args.model,
                  strategies=args.strategies,
                  tasks=args.tasks,
                  total_cost_usd=total_cost,
                  )

    print("=" * 60)
    print("  PHASE D COMPLETE")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
