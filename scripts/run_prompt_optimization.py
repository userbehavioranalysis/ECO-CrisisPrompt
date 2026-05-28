#!/usr/bin/env python
"""
Phase E: Prompt Optimization Baselines

Runs ProTeGi-style and IDAP-APE-style prompt optimization on:
    1. HumAID standard split
    2. CrisisBench humanitarian
    3. CrisisBench informativeness

Usage:
    # Set environment first:
    # $env:OPENAI_API_KEY = "local"
    # $env:OPENAI_BASE_URL = "http://localhost:11434/v1"
    # $env:OLLAMA_NATIVE = "1"

    # ProTeGi on HumAID (20-sample smoke test):
    python scripts/run_prompt_optimization.py --method protegi --task humaid_standard --model qwen3.5:27b --max-samples 20 --max-iterations 1

    # Full ProTeGi (500 samples, 3 iterations):
    python scripts/run_prompt_optimization.py --method protegi --task humaid_standard --model qwen3.5:27b --max-samples 500 --max-iterations 3

    # IDAP-APE on all tasks:
    python scripts/run_prompt_optimization.py --method idap_ape --tasks humaid_standard cb_humanitarian cb_informativeness --model qwen3.5:27b --max-samples 500

Outputs:
    outputs/runs/prompt_optimization/protegi/*.json
    outputs/runs/prompt_optimization/idap_ape/*.json
    outputs/tables/table_prompt_optimizer_baselines.csv
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CrisisSample
from src.utils.cost import LLMClient
from src.utils.io import read_jsonl, write_jsonl, write_json, write_csv, ensure_dir
from src.utils.logging import ExperimentLogger
from src.prompts.templates import HUMANITARIAN_LABELS, INFORMATIVENESS_LABELS
from src.prompts.parser import parse_llm_output
from src.evaluation.metrics import compute_metrics, compute_binary_metrics
from src.optimizers.protegi_style import ProTeGiOptimizer, ProTeGiConfig
from src.optimizers.idap_ape_style import IDAPAPEOptimizer, IDAPAPEConfig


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


def get_task_config(task_name: str):
    """Get task-specific configuration."""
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
    parser = argparse.ArgumentParser(description="Run prompt optimization baselines")
    parser.add_argument("--method", type=str, choices=["protegi", "idap_ape", "both"],
                        default="both", help="Optimization method to run")
    parser.add_argument("--tasks", nargs="+",
                        default=["humaid_standard", "cb_humanitarian", "cb_informativeness"],
                        help="Tasks to run")
    parser.add_argument("--model", type=str, default="qwen3.5:27b",
                        help="LLM model name")
    parser.add_argument("--max-samples", type=int, default=500,
                        help="Max test samples for final evaluation")
    parser.add_argument("--max-iterations", type=int, default=3,
                        help="Max optimization iterations")
    parser.add_argument("--beam-width", type=int, default=4,
                        help="Beam width for ProTeGi")
    parser.add_argument("--num-examples", type=int, default=5,
                        help="Number of few-shot examples for IDAP-APE")
    parser.add_argument("--uncertainty-batch", type=int, default=50,
                        help="Number of samples for uncertainty estimation in IDAP-APE")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="LLM temperature for evaluation (0=max determinism)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable response caching")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/runs/prompt_optimization")
    args = parser.parse_args()

    # Check API key
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        print("  Set it via: $env:OPENAI_API_KEY = 'local'")
        print("  Exiting.")
        return 1

    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / args.output_dir
    ensure_dir(str(output_dir))

    # Initialize LLM client
    client = LLMClient(
        model=args.model,
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=args.temperature,
        cache_dir=str(project_root / "outputs" / "cache"),
    )
    print(f"LLM Client: model={args.model}, temperature={args.temperature}")
    print(f"Cache: {'DISABLED' if args.no_cache else 'ENABLED'}")
    print(f"Method: {args.method}")
    print(f"Max iterations: {args.max_iterations}")

    all_results = []

    for task_name in args.tasks:
        print("\n" + "=" * 60)
        print(f"  TASK: {task_name}")
        print("=" * 60)

        task_config = get_task_config(task_name)
        is_binary = task_config["is_binary"]
        task_type = task_config["task_type"]
        allowed_labels = task_config["allowed_labels"]
        use_cache = not args.no_cache

        # Load data
        train_samples = load_samples(str(project_root / task_config["train_path"]), max_samples=500)
        dev_samples = load_samples(str(project_root / task_config["dev_path"]), max_samples=200)
        test_samples = load_samples(str(project_root / task_config["test_path"]), max_samples=args.max_samples)
        print(f"  Train: {len(train_samples)}, Dev: {len(dev_samples)}, Test: {len(test_samples)}")

        # ─── ProTeGi ──────────────────────────────────────────────
        if args.method in ("protegi", "both"):
            print(f"\n  --- ProTeGi-style Optimization ---")
            
            protegi_config = ProTeGiConfig(
                max_iterations=args.max_iterations,
                beam_width=args.beam_width,
                train_batch_size=50,
                dev_batch_size=100,
                model=args.model,
                temperature=0.3,  # Higher for generation
                task=task_type,
            )
            
            optimizer = ProTeGiOptimizer(client=client, config=protegi_config)
            
            t0 = time.time()
            result = optimizer.optimize(
                train_samples=train_samples,
                dev_samples=dev_samples,
                task_name=task_name,
                use_cache=use_cache,
            )
            elapsed = time.time() - t0

            # Final evaluation on test set with best prompt
            print(f"\n  ProTeGi: Evaluating best prompt on test set...")
            from src.prompts.templates import build_zero_shot_prompt
            
            # Evaluate with best prompt (zero-shot)
            y_true = []
            y_pred = []
            per_sample_test = []
            for sample in test_samples:
                user = f"Classify the following tweet:\n\n\"{sample.text}\""
                try:
                    response, _ = client.chat(result["best_prompt"], user, use_cache=use_cache)
                except Exception:
                    y_true.append(sample.label)
                    y_pred.append("error")
                    continue
                
                parsed = parse_llm_output(response, allowed_labels)
                parsed["id"] = sample.id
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
            method_dir = output_dir / "protegi"
            ensure_dir(str(method_dir))
            
            write_jsonl(str(method_dir / f"{task_name}_predictions.jsonl"), per_sample_test)
            write_json(str(method_dir / f"{task_name}_optimization_log.json"), result)
            write_json(str(method_dir / f"{task_name}_test_metrics.json"), test_metrics)
            
            # Record for summary table
            row = {
                "method": "protegi",
                "task": task_name,
                "model": args.model,
                "num_iterations": args.max_iterations,
                "beam_width": args.beam_width,
                "dev_reward_initial": result["initial_reward"],
                "dev_reward_best": result["best_reward"],
                "dev_improvement": result["improvement"],
                "test_samples": len(test_samples),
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
            
            # Cost info
            cost = client.get_cost_summary()
            row["total_cost_usd"] = cost["total_cost_usd"]
            row["total_calls"] = cost["total_calls"]
            
            all_results.append(row)
            
            if is_binary:
                print(f"  ProTeGi test: F1={test_metrics.get('f1', 'N/A'):.4f}")
            else:
                print(f"  ProTeGi test: MF1={test_metrics.get('macro_f1', 'N/A'):.4f}, "
                      f"CritR={test_metrics.get('critical_recall_macro', 'N/A'):.4f}")

        # ─── IDAP-APE ─────────────────────────────────────────────
        if args.method in ("idap_ape", "both"):
            print(f"\n  --- IDAP-APE-style Optimization ---")
            
            idap_config = IDAPAPEConfig(
                max_iterations=args.max_iterations,
                num_examples=args.num_examples,
                num_candidates=4,
                uncertainty_batch_size=args.uncertainty_batch,
                dev_batch_size=100,
                model=args.model,
                temperature=args.temperature,
                task=task_type,
            )
            
            optimizer = IDAPAPEOptimizer(client=client, config=idap_config)
            
            t0 = time.time()
            result = optimizer.optimize(
                train_samples=train_samples,
                dev_samples=dev_samples,
                task_name=task_name,
                use_cache=use_cache,
            )
            elapsed = time.time() - t0

            # Final evaluation on test set
            print(f"\n  IDAP-APE: Evaluating best config on test set...")
            
            y_true = []
            y_pred = []
            per_sample_test = []
            best_examples = result.get("best_examples", [])
            
            for sample in test_samples:
                if best_examples:
                    from src.prompts.templates import format_few_shot_examples
                    system = result["best_prompt"]
                    if best_examples:
                        system += format_few_shot_examples(best_examples)
                    user = f"Now classify this tweet:\n\n\"{sample.text}\""
                else:
                    system = result["best_prompt"]
                    user = f"Classify the following tweet:\n\n\"{sample.text}\""
                
                try:
                    response, _ = client.chat(system, user, use_cache=use_cache)
                except Exception:
                    y_true.append(sample.label)
                    y_pred.append("error")
                    continue
                
                parsed = parse_llm_output(response, allowed_labels)
                parsed["id"] = sample.id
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
            method_dir = output_dir / "idap_ape"
            ensure_dir(str(method_dir))
            
            write_jsonl(str(method_dir / f"{task_name}_predictions.jsonl"), per_sample_test)
            
            # Make result JSON-serializable (CrisisSample objects not serializable)
            result_save = dict(result)
            if "best_examples" in result_save and result_save["best_examples"] is not None:
                result_save["best_examples"] = [e.to_dict() if hasattr(e, 'to_dict') else str(e) for e in result_save["best_examples"]]
            
            write_json(str(method_dir / f"{task_name}_optimization_log.json"), result_save)
            write_json(str(method_dir / f"{task_name}_test_metrics.json"), test_metrics)
            
            row = {
                "method": "idap_ape",
                "task": task_name,
                "model": args.model,
                "num_iterations": args.max_iterations,
                "num_examples": args.num_examples,
                "dev_reward_initial": result["initial_reward"],
                "dev_reward_best": result["best_reward"],
                "dev_improvement": result["improvement"],
                "test_samples": len(test_samples),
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
            
            cost = client.get_cost_summary()
            row["total_cost_usd"] = cost["total_cost_usd"]
            row["total_calls"] = cost["total_calls"]
            
            all_results.append(row)
            
            if is_binary:
                print(f"  IDAP-APE test: F1={test_metrics.get('f1', 'N/A'):.4f}")
            else:
                print(f"  IDAP-APE test: MF1={test_metrics.get('macro_f1', 'N/A'):.4f}, "
                      f"CritR={test_metrics.get('critical_recall_macro', 'N/A'):.4f}")

    # ─── Save summary table ──────────────────────────────────────
    tables_dir = project_root / "outputs" / "tables"
    ensure_dir(str(tables_dir))
    
    if all_results:
        fieldnames = list(all_results[0].keys())
        # Ensure all rows have same keys
        for row in all_results:
            for key in fieldnames:
                if key not in row:
                    row[key] = ""
        
        write_csv(str(tables_dir / "table_prompt_optimizer_baselines.csv"), all_results)
        print(f"\n  Results table -> {tables_dir / 'table_prompt_optimizer_baselines.csv'}")

    # ─── Summary ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PROMPT OPTIMIZATION BASELINES SUMMARY")
    print("=" * 60)
    for r in all_results:
        method = r.get("method", "?")
        task = r.get("task", "?")
        mf1 = r.get("macro_f1", r.get("f1", "N/A"))
        critr = r.get("critical_recall_macro", "N/A")
        if isinstance(mf1, float):
            mf1_str = f"{mf1:.4f}"
        else:
            mf1_str = str(mf1)
        if isinstance(critr, float):
            critr_str = f"{critr:.4f}"
        else:
            critr_str = str(critr)
        print(f"  {method:<12} {task:<25} F1={mf1_str}  CritR={critr_str}")

    print("\n  PHASE E COMPLETE")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())