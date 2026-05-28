#!/usr/bin/env python
"""
Phase 1.4: TextGrad-ECO Smoke Test

Verifies that TextGrad-ECO Architecture C optimization loop works end-to-end:
  1. Optimizer (27B) generates critique on train batch
  2. Optimizer (27B) applies text gradient → produces candidate prompts
  3. Evaluator (4B) scores candidates on dev batch
  4. Best candidate selected by evaluator score
  5. Early stopping / patience works
  6. Test evaluation with evaluator model

Usage:
    $env:OLLAMA_NATIVE = "1"
    $env:OPENAI_API_KEY = "local"
    $env:OPENAI_BASE_URL = "http://localhost:11434/v1"
    
    python scripts/smoke_textgrad_eco.py
    python scripts/smoke_textgrad_eco.py --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --iterations 2
    python scripts/smoke_textgrad_eco.py --optimizer-model qwen3.5:9b --evaluator-model qwen3.5:2b --iterations 2 --quick
"""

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

import argparse
from src.datasets.schema import CrisisSample
from src.utils.cost import DualModelClient
from src.utils.io import read_jsonl
from src.prompts.templates import HUMANITARIAN_LABELS, INFORMATIVENESS_LABELS
from src.prompts.parser import parse_llm_output, compute_parse_stats
from src.evaluation.metrics import compute_metrics, compute_binary_metrics
from src.optimizers.textgrad_optimizer import TextGradOptimizer, TextGradConfig
from src.optimizers.eco_crisis_prompt import DEFAULT_COMPONENTS, build_component_prompt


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


def main():
    parser = argparse.ArgumentParser(description="TextGrad-ECO Smoke Test")
    parser.add_argument("--optimizer-model", type=str, default="qwen3.5:27b")
    parser.add_argument("--evaluator-model", type=str, default="qwen3.5:4b")
    parser.add_argument("--iterations", type=int, default=2, help="Number of optimization iterations")
    parser.add_argument("--quick", action="store_true", help="Use very small batches for fast test")
    parser.add_argument("--task", type=str, default="humaid_standard",
                        choices=["humaid_standard", "cb_humanitarian", "cb_informativeness"])
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    # Data paths
    if args.task == "humaid_standard":
        train_path = project_root / "outputs" / "samples" / "humaid_train.jsonl"
        dev_path = project_root / "outputs" / "samples" / "humaid_dev.jsonl"
        test_path = project_root / "outputs" / "samples" / "humaid_test.jsonl"
        task_type = "humanitarian"
        is_binary = False
        allowed_labels = HUMANITARIAN_LABELS
    elif args.task == "cb_humanitarian":
        train_path = project_root / "outputs" / "samples" / "crisisbench_humanitarian_train.jsonl"
        dev_path = project_root / "outputs" / "samples" / "crisisbench_humanitarian_dev.jsonl"
        test_path = project_root / "outputs" / "samples" / "crisisbench_humanitarian_test.jsonl"
        task_type = "humanitarian"
        is_binary = False
        allowed_labels = HUMANITARIAN_LABELS
    else:
        train_path = project_root / "outputs" / "samples" / "crisisbench_informativeness_train.jsonl"
        dev_path = project_root / "outputs" / "samples" / "crisisbench_informativeness_dev.jsonl"
        test_path = project_root / "outputs" / "samples" / "crisisbench_informativeness_test.jsonl"
        task_type = "informativeness"
        is_binary = True
        allowed_labels = INFORMATIVENESS_LABELS

    # Load data
    train_n = 20 if args.quick else 50
    dev_n = 30 if args.quick else 100
    test_n = 20 if args.quick else 50

    train_samples = load_samples(str(train_path), max_samples=train_n)
    dev_samples = load_samples(str(dev_path), max_samples=dev_n)
    test_samples = load_samples(str(test_path), max_samples=test_n)

    print("=" * 70)
    print("  TextGrad-ECO (Architecture C) Smoke Test")
    print("=" * 70)
    print(f"  Task: {args.task}")
    print(f"  Optimizer: {args.optimizer_model}")
    print(f"  Evaluator: {args.evaluator_model}")
    print(f"  Iterations: {args.iterations}")
    print(f"  Train: {len(train_samples)}, Dev: {len(dev_samples)}, Test: {len(test_samples)}")
    print()

    # Initialize dual client
    dual_client = DualModelClient(
        optimizer_model=args.optimizer_model,
        evaluator_model=args.evaluator_model,
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        base_url=os.environ.get("OPENAI_BASE_URL"),
        optimizer_temperature=0.3,
        evaluator_temperature=0.0,
        max_tokens=512,
        cache_dir=str(project_root / "outputs" / "cache"),
    )

    # Configure optimizer
    config = TextGradConfig(
        optimizer_model=args.optimizer_model,
        evaluator_model=args.evaluator_model,
        max_iterations=args.iterations,
        patience=2,
        num_candidates_per_iteration=2,
        train_batch_size=min(20, len(train_samples)),
        dev_batch_size=min(30, len(dev_samples)),
        num_few_shot=3 if args.quick else 5,
        temperature_optimizer=0.3,
        temperature_evaluator=0.0,
        task=task_type,
        seed=42,
    )

    optimizer = TextGradOptimizer(
        optimizer_client=dual_client.optimizer,
        evaluator_client=dual_client.evaluator,
        config=config,
    )

    # Run optimization
    print("  Starting TextGrad-ECO optimization...")
    t0 = time.time()
    result = optimizer.optimize(
        train_samples=train_samples,
        dev_samples=dev_samples,
        task_name=args.task,
        use_cache=True,
    )
    elapsed = time.time() - t0

    print(f"\n  === Optimization Results ===")
    print(f"  Elapsed: {elapsed:.1f}s")
    print(f"  Iterations run: {result.get('iterations_run', 'N/A')}")
    print(f"  Initial reward: {result['initial_score']:.4f}")
    print(f"  Best reward: {result['best_score']:.4f}")
    print(f"  Improvement: {result['improvement']:.4f}")

    # Evaluate best prompt on test set with evaluator model
    print(f"\n  Evaluating best prompt on test set...")
    best_components = result["best_components"]
    from src.prompts.templates import format_few_shot_examples

    y_true = []
    y_pred = []
    per_sample = []

    evaluator = dual_client.evaluator
    for sample in test_samples:
        system = build_component_prompt(best_components, task=task_type)
        user = f"Classify the following tweet:\n\n\"{sample.text}\""

        try:
            response, _ = evaluator.chat(system, user, use_cache=True)
            parsed = parse_llm_output(response, allowed_labels)
            parsed["id"] = sample.id
            parsed["gold_label"] = sample.label
            parsed["pred_label"] = parsed["label"]
            per_sample.append(parsed)
            y_true.append(sample.label)
            y_pred.append(parsed["label"])
        except Exception as e:
            y_true.append(sample.label)
            y_pred.append("error")
            per_sample.append({
                "id": sample.id, "gold_label": sample.label,
                "pred_label": "error", "parse_success": False,
            })

    if is_binary:
        test_metrics = compute_binary_metrics(y_true, y_pred, positive_label="informative")
        print(f"  F1: {test_metrics.get('f1', 0):.4f}")
        print(f"  Precision: {test_metrics.get('precision', 0):.4f}")
        print(f"  Recall: {test_metrics.get('recall', 0):.4f}")
    else:
        test_metrics = compute_metrics(y_true, y_pred, labels=allowed_labels)
        print(f"  Macro-F1: {test_metrics.get('macro_f1', 0):.4f}")
        print(f"  Critical Recall: {test_metrics.get('critical_recall_macro', 0):.4f}")
        print(f"  Accuracy: {test_metrics.get('accuracy', 0):.4f}")

    parse_stats = compute_parse_stats(per_sample)
    print(f"  Parse success rate: {parse_stats['parse_success_rate']:.1%}")

    # Cost summary
    cost = dual_client.get_cost_summary()
    print(f"\n  === Cost Summary ===")
    print(f"  Optimizer calls: {cost.get('optimizer', {}).get('total_calls', 0)}")
    print(f"  Evaluator calls: {cost.get('evaluator', {}).get('total_calls', 0)}")
    print(f"  Total latency: {cost.get('total_latency_s', 0):.1f}s")

    # Verification checks
    PASS = 0
    FAIL = 0

    print(f"\n  === Verification ===")
    if result['initial_score'] > 0:
        PASS += 1
        print(f"  [PASS] Initial reward > 0: {result['initial_score']:.4f}")
    else:
        FAIL += 1
        print(f"  [FAIL] Initial reward <= 0: {result['initial_score']:.4f}")

    if result['improvement'] > 0:
        PASS += 1
        print(f"  [PASS] Reward improved: +{result['improvement']:.4f}")
    else:
        FAIL += 1
        print(f"  [FAIL] Reward did not improve: {result['improvement']:.4f}")

    if parse_stats['parse_success_rate'] >= 0.85:
        PASS += 1
        print(f"  [PASS] Parse rate >= 85%: {parse_stats['parse_success_rate']:.1%}")
    else:
        FAIL += 1
        print(f"  [FAIL] Parse rate < 85%: {parse_stats['parse_success_rate']:.1%}")

    # Check that optimizer and evaluator were both used
    opt_calls = cost.get('optimizer', {}).get('total_calls', 0)
    eval_calls = cost.get('evaluator', {}).get('total_calls', 0)
    if opt_calls > 0 and eval_calls > 0:
        PASS += 1
        print(f"  [PASS] Both models used: optimizer={opt_calls}, evaluator={eval_calls}")
    else:
        FAIL += 1
        print(f"  [FAIL] Dual-model not verified: optimizer={opt_calls}, evaluator={eval_calls}")

    # Check Architecture C: evaluator made MORE calls than optimizer (since evaluator scores every candidate)
    if eval_calls > opt_calls:
        PASS += 1
        print(f"  [PASS] Architecture C verified: evaluator calls ({eval_calls}) > optimizer calls ({opt_calls})")
    else:
        FAIL += 1
        print(f"  [FAIL] Architecture C NOT verified: evaluator calls ({eval_calls}) <= optimizer calls ({opt_calls})")

    print(f"\n  Total PASS: {PASS}, FAIL: {FAIL}")

    # Save results
    output_dir = project_root / "outputs" / "smoke_test" / "textgrad_eco"
    output_dir.mkdir(parents=True, exist_ok=True)

    import json
    summary = {
        "task": args.task,
        "optimizer_model": args.optimizer_model,
        "evaluator_model": args.evaluator_model,
        "iterations": args.iterations,
        "initial_reward": result["initial_score"],
        "best_reward": result["best_score"],
        "improvement": result["improvement"],
        "iterations_run": result.get("iterations_run", "N/A"),
        "parse_success_rate": parse_stats["parse_success_rate"],
        "test_metrics": {k: str(v) for k, v in test_metrics.items() if isinstance(v, (int, float))},
        "optimizer_calls": opt_calls,
        "evaluator_calls": eval_calls,
        "elapsed_s": round(elapsed, 1),
        "PASS": PASS,
        "FAIL": FAIL,
    }
    with open(output_dir / "textgrad_eco_smoke_test.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Results saved to {output_dir / 'textgrad_eco_smoke_test.json'}")

    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())