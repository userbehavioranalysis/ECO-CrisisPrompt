#!/usr/bin/env python
"""
Phase 1: TextGrad-ECO + Architecture C — Run Optimization

Architecture C: Large model (27B) generates critique and modifies components;
                 Small model (4B) evaluates candidates and selects the best.

Usage:
    # Set environment:
    $env:OLLAMA_NATIVE = "1"
    $env:OPENAI_API_KEY = "local"
    $env:OPENAI_BASE_URL = "http://localhost:11434/v1"

    # Smoke test (3 iterations, 20 samples):
    python scripts/run_textgrad_eco.py --task humaid_standard \
        --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b \
        --max-iterations 3 --max-samples 20

    # Full evaluation:
    python scripts/run_textgrad_eco.py --task humaid_standard \
        --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b \
        --max-iterations 5 --max-samples 500
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ensure environment
if os.environ.get("OLLAMA_NATIVE", "").lower() not in {"1", "true", "yes", "on"}:
    os.environ["OLLAMA_NATIVE"] = "1"
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "local"
if not os.environ.get("OPENAI_BASE_URL"):
    os.environ["OPENAI_BASE_URL"] = "http://localhost:11434/v1"

# Fix Windows console encoding
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr.encoding != "utf-8":
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from src.datasets.schema import CrisisSample
from src.utils.cost import LLMClient, DualModelClient
from src.utils.io import read_jsonl, write_jsonl, write_json, write_csv, ensure_dir
from src.utils.logging import ExperimentLogger
from src.prompts.templates import (
    HUMANITARIAN_LABELS, INFORMATIVENESS_LABELS,
    format_few_shot_examples,
)
from src.prompts.parser import parse_llm_output, compute_parse_stats
from src.evaluation.metrics import compute_metrics, compute_binary_metrics
from src.optimizers.textgrad_optimizer import TextGradOptimizer, TextGradConfig
from src.optimizers.eco_crisis_prompt import (
    DEFAULT_COMPONENTS,
    build_component_prompt,
)


def load_samples(filepath, max_samples=None):
    """Load CrisisSample objects from JSONL file."""
    samples = []
    for d in read_jsonl(filepath):
        try:
            samples.append(CrisisSample(**d))
        except Exception:
            pass
        if max_samples and len(samples) >= max_samples:
            break
    return samples


def get_task_config(task_name):
    """Get paths and config for a given task."""
    project_root = Path(__file__).resolve().parent.parent
    if task_name == "humaid_standard":
        return {
            "train_path": str(project_root / "outputs" / "samples" / "humaid_train.jsonl"),
            "dev_path": str(project_root / "outputs" / "samples" / "humaid_dev.jsonl"),
            "test_path": str(project_root / "outputs" / "samples" / "humaid_test.jsonl"),
            "task_type": "humanitarian",
            "is_binary": False,
            "allowed_labels": HUMANITARIAN_LABELS,
        }
    elif task_name == "cb_humanitarian":
        return {
            "train_path": str(project_root / "outputs" / "samples" / "crisisbench_humanitarian_train.jsonl"),
            "dev_path": str(project_root / "outputs" / "samples" / "crisisbench_humanitarian_dev.jsonl"),
            "test_path": str(project_root / "outputs" / "samples" / "crisisbench_humanitarian_test.jsonl"),
            "task_type": "humanitarian",
            "is_binary": False,
            "allowed_labels": HUMANITARIAN_LABELS,
        }
    elif task_name == "cb_informativeness":
        return {
            "train_path": str(project_root / "outputs" / "samples" / "crisisbench_informativeness_train.jsonl"),
            "dev_path": str(project_root / "outputs" / "samples" / "crisisbench_informativeness_dev.jsonl"),
            "test_path": str(project_root / "outputs" / "samples" / "crisisbench_informativeness_test.jsonl"),
            "task_type": "informativeness",
            "is_binary": True,
            "allowed_labels": INFORMATIVENESS_LABELS,
        }
    else:
        raise ValueError(f"Unknown task: {task_name}")


def main():
    parser = argparse.ArgumentParser(
        description="TextGrad-ECO with Architecture C: Large model generates, small model selects"
    )
    # Task selection
    parser.add_argument("--task", type=str, default="humaid_standard",
                        choices=["humaid_standard", "cb_humanitarian", "cb_informativeness"],
                        help="Task to run")
    # Architecture C models
    parser.add_argument("--optimizer-model", type=str, default="qwen3.5:27b",
                        help="Large model for generating critique and modifying prompts")
    parser.add_argument("--evaluator-model", type=str, default="qwen3.5:4b",
                        help="Small model for evaluating candidates and selecting best")
    # Optimization params
    parser.add_argument("--max-iterations", type=int, default=5,
                        help="Max optimization iterations")
    parser.add_argument("--patience", type=int, default=2,
                        help="Early stopping patience (consecutive no-improvement rounds)")
    parser.add_argument("--num-candidates", type=int, default=2,
                        help="Number of candidates per iteration")
    parser.add_argument("--max-samples", type=int, default=500,
                        help="Max test samples for final evaluation")
    parser.add_argument("--train-batch", type=int, default=50,
                        help="Samples per train batch for error diagnosis")
    parser.add_argument("--dev-batch", type=int, default=100,
                        help="Samples per dev batch for evaluation")
    parser.add_argument("--num-few-shot", type=int, default=5,
                        help="Number of few-shot examples")
    # Ablation flags
    parser.add_argument("--ablation-no-error-taxonomy", action="store_true",
                        help="Ablation: random component selection")
    parser.add_argument("--ablation-no-component-localization", action="store_true",
                        help="Ablation: update all components instead of targeted ones")
    parser.add_argument("--ablation-no-multi-objective", action="store_true",
                        help="Ablation: use only macro_F1 as reward")
    # Misc
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable LLM response caching")
    parser.add_argument("--output-dir", type=str, default="outputs/runs/textgrad_eco")

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / args.output_dir / f"{args.optimizer_model.replace(':', '_')}_eval_{args.evaluator_model.replace(':', '_')}"
    ensure_dir(str(output_dir))

    task_config = get_task_config(args.task)
    is_binary = task_config["is_binary"]
    task_type = task_config["task_type"]
    allowed_labels = task_config["allowed_labels"]
    use_cache = not args.no_cache

    # Initialize dual-model client
    dual_client = DualModelClient(
        optimizer_model=args.optimizer_model,
        evaluator_model=args.evaluator_model,
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        base_url=os.environ.get("OPENAI_BASE_URL"),
        optimizer_temperature=0.3,  # More creative for generation
        evaluator_temperature=0.0,   # Deterministic for evaluation
        max_tokens=512,
        cache_dir=str(project_root / "outputs" / "cache"),
    )

    # Load data
    train_samples = load_samples(task_config["train_path"], max_samples=500)
    dev_samples = load_samples(task_config["dev_path"], max_samples=200)
    test_samples = load_samples(task_config["test_path"], max_samples=args.max_samples)
    print(f"  Train: {len(train_samples)}, Dev: {len(dev_samples)}, Test: {len(test_samples)}")

    # Configure optimizer
    config = TextGradConfig(
        optimizer_model=args.optimizer_model,
        evaluator_model=args.evaluator_model,
        max_iterations=args.max_iterations,
        patience=args.patience,
        num_candidates_per_iteration=args.num_candidates,
        train_batch_size=args.train_batch,
        dev_batch_size=args.dev_batch,
        num_few_shot=args.num_few_shot,
        temperature_optimizer=0.3,
        temperature_evaluator=0.0,
        task=task_type,
        seed=42,
        ablation_no_error_taxonomy=args.ablation_no_error_taxonomy,
        ablation_no_component_localization=args.ablation_no_component_localization,
        ablation_no_multi_objective=args.ablation_no_multi_objective,
    )

    optimizer = TextGradOptimizer(
        optimizer_client=dual_client.optimizer,
        evaluator_client=dual_client.evaluator,
        config=config,
    )

    # Run optimization
    print(f"\n  === TextGrad-ECO (Architecture C) ===")
    print(f"  Task: {args.task}")
    print(f"  Optimizer model: {args.optimizer_model}")
    print(f"  Evaluator model: {args.evaluator_model}")
    print(f"  Max iterations: {args.max_iterations}")
    print(f"  Patience: {args.patience}")
    print(f"  Candidates per iteration: {args.num_candidates}")

    t0 = time.time()
    result = optimizer.optimize(
        train_samples=train_samples,
        dev_samples=dev_samples,
        task_name=args.task,
        use_cache=use_cache,
    )
    elapsed = time.time() - t0

    print(f"\n  Optimization complete in {elapsed:.0f}s")
    print(f"  Initial reward: {result['initial_score']:.4f}")
    print(f"  Best reward: {result['best_score']:.4f}")
    print(f"  Improvement: {result['improvement']:.4f}")

    # Evaluate best prompt on test set using EVALUATOR model
    print(f"\n  Evaluating best prompt on test set (evaluator={args.evaluator_model})...")
    best_components = result["best_components"]
    best_examples = result.get("best_examples", [])

    y_true = []
    y_pred = []
    per_sample_test = []

    evaluator_client = dual_client.evaluator

    for sample in test_samples:
        system = build_component_prompt(best_components, task=task_type)
        if best_examples:
            system += format_few_shot_examples(best_examples)
            user = f"Now classify this tweet:\n\n\"{sample.text}\""
        else:
            user = f"Classify the following tweet:\n\n\"{sample.text}\""

        try:
            response, _ = evaluator_client.chat(system, user, use_cache=use_cache)
        except Exception as e:
            y_true.append(sample.label)
            y_pred.append("error")
            per_sample_test.append({
                "id": sample.id, "gold_label": sample.label,
                "pred_label": "error", "parse_success": False,
                "rationale": f"API error: {str(e)[:100]}",
            })
            continue

        parsed = parse_llm_output(response, allowed_labels)
        parsed["id"] = sample.id
        parsed["text"] = sample.text[:200]
        parsed["gold_label"] = sample.label
        parsed["pred_label"] = parsed["label"]

        per_sample_test.append(parsed)
        y_true.append(sample.label)
        y_pred.append(parsed["label"])

    if is_binary:
        test_metrics = compute_binary_metrics(y_true, y_pred, positive_label="informative")
    else:
        test_metrics = compute_metrics(y_true, y_pred, labels=allowed_labels)

    # Parse statistics
    parse_stats = compute_parse_stats(per_sample_test)

    # Ablation name
    ablation_flags = []
    if args.ablation_no_error_taxonomy:
        ablation_flags.append("no_error_taxonomy")
    if args.ablation_no_component_localization:
        ablation_flags.append("no_component_localization")
    if args.ablation_no_multi_objective:
        ablation_flags.append("no_multi_objective")
    ablation_name = "_".join(ablation_flags) if ablation_flags else "textgrad_eco"
    method_dir = output_dir / ablation_name
    ensure_dir(str(method_dir))

    # Save results
    write_jsonl(str(method_dir / f"{args.task}_predictions.jsonl"), per_sample_test)

    result_save = dict(result)
    if "best_examples" in result_save and result_save["best_examples"] is not None:
        result_save["best_examples"] = [
            e.to_dict() if hasattr(e, 'to_dict') else str(e)
            for e in result_save["best_examples"]
        ]

    write_json(str(method_dir / f"{args.task}_optimization_log.json"), result_save)
    write_json(str(method_dir / f"{args.task}_test_metrics.json"), test_metrics)
    write_json(str(method_dir / f"{args.task}_best_components.json"), best_components)

    # Cost summary
    cost = dual_client.get_cost_summary()
    print(f"\n  === TextGrad-ECO Test Results ===")
    if is_binary:
        print(f"  F1: {test_metrics.get('f1', 'N/A'):.4f}")
        print(f"  Precision: {test_metrics.get('precision', 'N/A'):.4f}")
        print(f"  Recall: {test_metrics.get('recall', 'N/A'):.4f}")
    else:
        print(f"  Macro-F1: {test_metrics.get('macro_f1', 'N/A'):.4f}")
        print(f"  Critical Recall: {test_metrics.get('critical_recall_macro', 'N/A'):.4f}")
        print(f"  Accuracy: {test_metrics.get('accuracy', 'N/A'):.4f}")
    print(f"  Parse success rate: {parse_stats['parse_success_rate']:.1%}")
    print(f"  Optimizer calls: {cost.get('optimizer', {}).get('total_calls', 0)}")
    print(f"  Evaluator calls: {cost.get('evaluator', {}).get('total_calls', 0)}")
    print(f"  Total latency: {cost.get('total_latency_s', 0):.1f}s")

    # Save summary
    row = {
        "method": f"textgrad_eco_c_{args.optimizer_model.replace(':', '_')}_{args.evaluator_model.replace(':', '_')}",
        "task": args.task,
        "optimizer_model": args.optimizer_model,
        "evaluator_model": args.evaluator_model,
        "num_iterations": result.get("iterations_run", args.max_iterations),
        "patience": args.patience,
        "num_candidates": args.num_candidates,
        "dev_reward_initial": result["initial_score"],
        "dev_reward_best": result["best_score"],
        "dev_improvement": result["improvement"],
        "test_samples": len(test_samples),
        "parse_success_rate": parse_stats["parse_success_rate"],
        "optimizer_calls": cost.get("optimizer", {}).get("total_calls", 0),
        "evaluator_calls": cost.get("evaluator", {}).get("total_calls", 0),
        "total_latency_s": round(cost.get("total_latency_s", 0), 1),
        "elapsed_s": round(elapsed, 1),
    }
    if is_binary:
        row["f1"] = test_metrics.get("f1")
        row["precision"] = test_metrics.get("precision")
        row["recall"] = test_metrics.get("recall")
    else:
        row["macro_f1"] = test_metrics.get("macro_f1")
        row["accuracy"] = test_metrics.get("accuracy")
        row["critical_recall_macro"] = test_metrics.get("critical_recall_macro")

    write_json(str(method_dir / f"{args.task}_summary.json"), row)

    # Also append to the ECrisisPrompt table
    tables_dir = project_root / "outputs" / "tables"
    ensure_dir(str(tables_dir))
    eco_table_path = tables_dir / "table_textgrad_eco.csv"
    import csv
    fieldnames = sorted(row.keys())
    with open(eco_table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})

    print(f"\n  Results saved to {method_dir}")
    print(f"\n  TEXTGRAD-ECO (ARCHITECTURE C) EVALUATION COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())