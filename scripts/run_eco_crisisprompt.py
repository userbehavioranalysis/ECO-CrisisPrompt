#!/usr/bin/env python
"""
Phase F: ECO-CrisisPrompt Main Method Evaluation

Runs the ECO-CrisisPrompt optimizer on all tasks and evaluates on test set.

Usage:
    $env:OPENAI_API_KEY = "local"
    $env:OPENAI_BASE_URL = "http://localhost:11434/v1"
    $env:OLLAMA_NATIVE = "1"
    
    # Smoke test:
    python scripts/run_eco_crisisprompt.py --task humaid_standard --model qwen3.5:27b --max-samples 20 --max-iterations 1
    
    # Full evaluation:
    python scripts/run_eco_crisisprompt.py --task humaid_standard --model qwen3.5:27b --max-samples 500 --max-iterations 5
"""

import argparse
import json
import os
import sys
import time
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CrisisSample
from src.utils.cost import LLMClient
from src.utils.io import read_jsonl, write_jsonl, write_json, write_csv, ensure_dir
from src.utils.logging import ExperimentLogger
from src.prompts.templates import HUMANITARIAN_LABELS, INFORMATIVENESS_LABELS
from src.prompts.parser import parse_llm_output, compute_parse_stats
from src.evaluation.metrics import compute_metrics, compute_binary_metrics
from src.optimizers.eco_crisis_prompt import (
    ECOCrisisPromptOptimizer, ECOCrisisPromptConfig,
    build_component_prompt, DEFAULT_COMPONENTS,
)


def load_samples(filepath, max_samples=None):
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
    if task_name == "humaid_standard":
        return {
            "train_path": "outputs/samples/humaid_train.jsonl",
            "dev_path": "outputs/samples/humaid_dev.jsonl",
            "test_path": "outputs/samples/humaid_test.jsonl",
            "task_type": "humanitarian",
            "is_binary": False,
            "allowed_labels": HUMANITARIAN_LABELS,
        }
    elif task_name == "cb_humanitarian":
        return {
            "train_path": "outputs/samples/crisisbench_humanitarian_train.jsonl",
            "dev_path": "outputs/samples/crisisbench_humanitarian_dev.jsonl",
            "test_path": "outputs/samples/crisisbench_humanitarian_test.jsonl",
            "task_type": "humanitarian",
            "is_binary": False,
            "allowed_labels": HUMANITARIAN_LABELS,
        }
    elif task_name == "cb_informativeness":
        return {
            "train_path": "outputs/samples/crisisbench_informativeness_train.jsonl",
            "dev_path": "outputs/samples/crisisbench_informativeness_dev.jsonl",
            "test_path": "outputs/samples/crisisbench_informativeness_test.jsonl",
            "task_type": "informativeness",
            "is_binary": True,
            "allowed_labels": INFORMATIVENESS_LABELS,
        }
    else:
        raise ValueError(f"Unknown task: {task_name}")


def main():
    parser = argparse.ArgumentParser(description="Run ECO-CrisisPrompt evaluation")
    parser.add_argument("--task", type=str, default="humaid_standard",
                        choices=["humaid_standard", "cb_humanitarian", "cb_informativeness"])
    parser.add_argument("--model", type=str, default="qwen3.5:27b")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--train-batch", type=int, default=50)
    parser.add_argument("--dev-batch", type=int, default=100)
    parser.add_argument("--num-few-shot", type=int, default=5)
    parser.add_argument("--request-timeout", type=float, default=None,
                        help="Per LLM request timeout in seconds; defaults to LLM_REQUEST_TIMEOUT or 600")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output-dir", type=str, default="outputs/runs/eco_crisisprompt")
    # Ablation flags
    parser.add_argument("--ablation-no-error-taxonomy", action="store_true",
                        help="Ablation: random component selection instead of error-driven")
    parser.add_argument("--ablation-no-component-localization", action="store_true",
                        help="Ablation: update all components instead of targeted ones")
    parser.add_argument("--ablation-no-multi-objective", action="store_true",
                        help="Ablation: use only macro_F1 instead of multi-objective reward")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set. Exiting.")
        return 1

    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / args.output_dir
    ensure_dir(str(output_dir))

    task_config = get_task_config(args.task)
    is_binary = task_config["is_binary"]
    task_type = task_config["task_type"]
    allowed_labels = task_config["allowed_labels"]
    use_cache = not args.no_cache

    # Initialize client
    client = LLMClient(
        model=args.model,
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=0.3,  # Higher for generation diversity
        request_timeout=args.request_timeout,
        cache_dir=str(project_root / "outputs" / "cache"),
    )

    # Load data
    train_samples = load_samples(str(project_root / task_config["train_path"]), max_samples=500)
    dev_samples = load_samples(str(project_root / task_config["dev_path"]), max_samples=200)
    test_samples = load_samples(str(project_root / task_config["test_path"]), max_samples=args.max_samples)
    print(f"  Train: {len(train_samples)}, Dev: {len(dev_samples)}, Test: {len(test_samples)}")

    # Configure optimizer
    config = ECOCrisisPromptConfig(
        max_iterations=args.max_iterations,
        beam_width=args.beam_width,
        train_batch_size=args.train_batch,
        dev_batch_size=args.dev_batch,
        num_few_shot=args.num_few_shot,
        model=args.model,
        temperature=0.3,
        task=task_type,
        ablation_no_error_taxonomy=args.ablation_no_error_taxonomy,
        ablation_no_component_localization=args.ablation_no_component_localization,
        ablation_no_multi_objective=args.ablation_no_multi_objective,
    )

    optimizer = ECOCrisisPromptOptimizer(client=client, config=config)

    # Run optimization
    print(f"\n  === ECO-CrisisPrompt ===")
    print(f"  Task: {args.task}")
    print(f"  Model: {args.model}")
    print(f"  Max iterations: {args.max_iterations}")
    print(f"  Beam width: {args.beam_width}")
    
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

    # Evaluate best prompt on test set
    print(f"\n  Evaluating best prompt on test set...")
    best_components = result["best_components"]
    best_examples = result.get("best_examples", [])
    
    y_true = []
    y_pred = []
    per_sample_test = []
    
    for sample in test_samples:
        system = build_component_prompt(best_components, task=task_type)
        if best_examples:
            from src.prompts.templates import format_few_shot_examples
            system += format_few_shot_examples(best_examples)
            user = f"Now classify this tweet:\n\n\"{sample.text}\""
        else:
            user = f"Classify the following tweet:\n\n\"{sample.text}\""
        
        try:
            response, _ = client.chat(system, user, use_cache=use_cache)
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

    # Save results
    # Determine ablation name for output
    ablation_flags = []
    if args.ablation_no_error_taxonomy:
        ablation_flags.append("no_error_taxonomy")
    if args.ablation_no_component_localization:
        ablation_flags.append("no_component_localization")
    if args.ablation_no_multi_objective:
        ablation_flags.append("no_multi_objective")
    ablation_name = "_".join(ablation_flags) if ablation_flags else "eco_crisisprompt"
    method_dir = output_dir / ablation_name
    ensure_dir(str(method_dir))
    
    write_jsonl(str(method_dir / f"{args.task}_predictions.jsonl"), per_sample_test)
    
    # Make optimization result JSON-serializable
    result_save = dict(result)
    if "best_examples" in result_save and result_save["best_examples"] is not None:
        result_save["best_examples"] = [e.to_dict() if hasattr(e, 'to_dict') else str(e) for e in result_save["best_examples"]]
    
    write_json(str(method_dir / f"{args.task}_optimization_log.json"), result_save)
    write_json(str(method_dir / f"{args.task}_test_metrics.json"), test_metrics)
    
    # Save best components for reproducibility
    write_json(str(method_dir / f"{args.task}_best_components.json"), best_components)
    
    # Parse statistics
    parse_stats = compute_parse_stats(per_sample_test)
    
    # Summary
    print(f"\n  === ECO-CrisisPrompt Test Results ===")
    if is_binary:
        print(f"  F1: {test_metrics.get('f1', 'N/A'):.4f}")
    else:
        print(f"  Macro-F1: {test_metrics.get('macro_f1', 'N/A'):.4f}")
        print(f"  Critical Recall: {test_metrics.get('critical_recall_macro', 'N/A'):.4f}")
    print(f"  Parse success rate: {parse_stats['parse_success_rate']:.1%}")
    
    # Cost
    cost = client.get_cost_summary()
    print(f"  Total cost: ${cost['total_cost_usd']:.4f}")
    print(f"  Total tokens: {cost['total_tokens']}")
    print(f"  Total calls: {cost['total_calls']}")
    
    # Save summary table
    row = {
        "method": ablation_name,
        "task": args.task,
        "model": args.model,
        "num_iterations": args.max_iterations,
        "beam_width": args.beam_width,
        "num_few_shot": args.num_few_shot,
        "dev_reward_initial": result["initial_score"],
        "dev_reward_best": result["best_score"],
        "dev_improvement": result["improvement"],
        "test_samples": len(test_samples),
        "parse_success_rate": parse_stats["parse_success_rate"],
        "total_cost_usd": cost["total_cost_usd"],
        "total_tokens": cost["total_tokens"],
        "total_calls": cost["total_calls"],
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
    
    # Append to prompt optimizer table
    tables_dir = project_root / "outputs" / "tables"
    ensure_dir(str(tables_dir))
    table_path = tables_dir / "table_prompt_optimizer_baselines.csv"
    
    # Save summary to separate file
    eco_table_path = tables_dir / "table_eco_crisisprompt.csv"
    
    def read_table_rows(path):
        if not path.exists():
            return []
        with open(path, 'r', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t')
            return [r for r in reader]
    
    existing_rows = read_table_rows(table_path) + read_table_rows(eco_table_path)
    
    # Add new row, replacing any previous row for the same run configuration.
    key_fields = ["method", "task", "model", "num_iterations", "beam_width", "test_samples"]
    all_rows = []
    row_index = {}
    for existing in existing_rows + [row]:
        key = tuple(str(existing.get(k, "")) for k in key_fields)
        if key in row_index:
            all_rows[row_index[key]] = existing
        else:
            row_index[key] = len(all_rows)
            all_rows.append(existing)
    
    if all_rows:
        # Merge fieldnames from all rows
        all_fields = set()
        for r in all_rows:
            all_fields.update(r.keys())
        fieldnames = sorted(all_fields)
        with open(eco_table_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
            writer.writeheader()
            for r in all_rows:
                # Fill missing keys with empty string
                row_filled = {k: r.get(k, '') for k in fieldnames}
                writer.writerow(row_filled)
    
    print(f"\n  Results saved to {method_dir}")
    print(f"\n  PHASE F EVALUATION COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
