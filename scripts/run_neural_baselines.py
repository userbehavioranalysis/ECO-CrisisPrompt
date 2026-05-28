#!/usr/bin/env python
"""
Phase C: Neural Fine-tuning Baselines

Fine-tunes RoBERTa-base and BERTweet-base on:
    1. HumAID standard split
    2. CrisisBench humanitarian
    3. CrisisBench informativeness

Each model × task × seed combination is run independently.
Results aggregated across seeds (mean ± std).

Outputs:
    outputs/runs/neural_finetune/*.json
    outputs/tables/table_neural_baselines.csv
"""

import argparse
import json
import sys
import time
import os
import gc
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CrisisSample
from src.baselines.neural_finetune import NeuralClassifier
from src.evaluation.metrics import compute_metrics, compute_binary_metrics
from src.utils.io import read_jsonl, write_json, write_csv, ensure_dir, load_json
from src.utils.logging import ExperimentLogger


# ─── Model configs ───────────────────────────────────────────

MODEL_CONFIGS = {
    "roberta_base": {
        "name": "roberta-base",
        "display": "RoBERTa-base",
        "max_seq_length": 128,
    },
    "bertweet_base": {
        "name": "vinai/bertweet-base",
        "display": "BERTweet-base",
        "max_seq_length": 128,
    },
}

# ─── Training config ─────────────────────────────────────────

TRAINING_CONFIG = {
    "batch_size": 16,
    "eval_batch_size": 32,
    "learning_rate": 2e-5,
    "num_epochs": 10,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "early_stopping_patience": 3,
    "fp16": True,
    # Use subset for crisisbench (huge train sets)
    "max_train_samples": {
        "cb_humanitarian": 15000,
        "cb_informativeness": 15000,
        "humaid_standard": None,  # use all
        "humaid_heldout": None,
    },
}

SEEDS = [42, 123, 456]

# Quick mode for remaining runs: fewer epochs
QUICK_TRAINING = {
    "batch_size": 16,
    "eval_batch_size": 32,
    "learning_rate": 2e-5,
    "num_epochs": 5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "early_stopping_patience": 2,
    "fp16": True,
    "max_train_samples": {
        "cb_humanitarian": 15000,
        "cb_informativeness": 15000,
        "humaid_standard": None,
        "humaid_heldout": None,
    },
}

# ─── Helpers ──────────────────────────────────────────────────

def load_samples(filepath: str) -> List[CrisisSample]:
    samples = []
    for d in read_jsonl(filepath):
        try:
            samples.append(CrisisSample(**d))
        except Exception:
            pass
    return samples


def get_texts_labels(samples: List[CrisisSample]) -> Tuple[List[str], List[str]]:
    return [s.text for s in samples], [s.label for s in samples]


def run_single(
    model_config: Dict,
    model_display: str,
    task_name: str,
    train_samples: List[CrisisSample],
    dev_samples: List[CrisisSample],
    test_samples: List[CrisisSample],
    max_train: Optional[int],
    seed: int,
    is_binary: bool = False,
    positive_label: str = "informative",
) -> Dict[str, Any]:
    """Run single fine-tuning experiment."""
    train_texts, train_labels = get_texts_labels(train_samples)
    dev_texts, dev_labels = get_texts_labels(dev_samples) if dev_samples else (None, None)
    test_texts, test_labels = get_texts_labels(test_samples)

    # Label set
    all_labels = sorted(set(
        list(set(train_labels)) + 
        (list(set(dev_labels)) if dev_labels else []) +
        list(set(test_labels))
    ))

    # Initialize classifier
    clf = NeuralClassifier(
        model_name=model_config["name"],
        num_labels=len(all_labels),
        label_list=all_labels,
        max_seq_length=model_config.get("max_seq_length", 128),
        batch_size=TRAINING_CONFIG["batch_size"],
        eval_batch_size=TRAINING_CONFIG["eval_batch_size"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        num_epochs=TRAINING_CONFIG["num_epochs"],
        warmup_ratio=TRAINING_CONFIG["warmup_ratio"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        max_grad_norm=TRAINING_CONFIG["max_grad_norm"],
        early_stopping_patience=TRAINING_CONFIG["early_stopping_patience"],
        fp16=TRAINING_CONFIG["fp16"],
        seed=seed,
        max_train_samples=max_train,
    )

    try:
        # Fit
        clf.fit(train_texts, train_labels, dev_texts, dev_labels)

        # Predict
        preds = clf.predict(test_texts)

        # Metrics
        if is_binary:
            metrics = compute_binary_metrics(test_labels, preds, positive_label=positive_label)
            result = {
                "model": model_display,
                "task": task_name,
                "seed": seed,
                "num_train": len(train_texts),
                "num_test": len(test_texts),
                "num_classes": len(all_labels),
                "fit_time_s": clf.metrics.get("fit_time_s", 0),
                "gpu_memory_peak_gb": clf.metrics.get("gpu_memory_peak_gb", 0),
                "f1": metrics["f1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "false_negative_rate": metrics["false_negative_rate"],
            }
        else:
            m = compute_metrics(test_labels, preds, labels=all_labels)
            result = {
                "model": model_display,
                "task": task_name,
                "seed": seed,
                "num_train": len(train_texts),
                "num_test": len(test_texts),
                "num_classes": len(all_labels),
                "fit_time_s": clf.metrics.get("fit_time_s", 0),
                "gpu_memory_peak_gb": clf.metrics.get("gpu_memory_peak_gb", 0),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "critical_recall_macro": m["critical_recall_macro"],
                "critical_recall_weighted": m["critical_recall_weighted"],
                "critical_recall_worst": m["critical_recall_worst"],
                "per_class": m["per_class"],
            }

        return result

    finally:
        clf.cleanup()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def aggregate_across_seeds(
    seed_results: List[Dict[str, Any]],
    model_display: str,
    task_name: str,
    is_binary: bool = False,
) -> Dict[str, Any]:
    """Aggregate results across seeds (mean ± std)."""
    if not seed_results:
        return {}

    metric_keys = (
        ["f1", "precision", "recall", "false_negative_rate"]
        if is_binary
        else ["accuracy", "macro_f1", "weighted_f1",
              "critical_recall_macro", "critical_recall_weighted", "critical_recall_worst"]
    )

    agg = {
        "model": model_display,
        "task": task_name,
        "num_seeds": len(seed_results),
        "num_train": seed_results[0].get("num_train", 0),
        "num_test": seed_results[0].get("num_test", 0),
        "num_classes": seed_results[0].get("num_classes", 0),
        "fit_time_s_total": sum(r.get("fit_time_s", 0) for r in seed_results),
        "gpu_memory_peak_gb_max": max(r.get("gpu_memory_peak_gb", 0) for r in seed_results),
    }

    for key in metric_keys:
        values = [r[key] for r in seed_results if key in r]
        if values:
            agg[key] = {
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values)), 4),
            }

    agg["per_seed"] = seed_results
    return agg


def main():
    parser = argparse.ArgumentParser(description="Run neural fine-tuning baselines")
    parser.add_argument("--models", nargs="+",
                        default=["roberta_base", "bertweet_base"],
                        help="Models to run")
    parser.add_argument("--tasks", nargs="+",
                        default=["humaid_standard", "cb_humanitarian", "cb_informativeness"],
                        help="Tasks to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                        help="Random seeds")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: 1 seed, 1 epoch, small data")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 5 epochs, 15K max samples for CB tasks")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/runs/neural_finetune")
    parser.add_argument("--samples-dir", type=str,
                        default="outputs/samples")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    samples_dir = project_root / args.samples_dir
    run_dir = project_root / args.output_dir
    ensure_dir(str(run_dir))

    log = ExperimentLogger(str(project_root / "outputs" / "stats"), "phase_c_neural")

    if args.smoke:
        print("SMOKE MODE: 1 seed, 1 epoch, max 500 train samples")
        TRAINING_CONFIG["num_epochs"] = 1
        TRAINING_CONFIG["early_stopping_patience"] = 0
        for k in TRAINING_CONFIG["max_train_samples"]:
            TRAINING_CONFIG["max_train_samples"][k] = 500
        seeds_to_run = [SEEDS[0]]
    elif args.quick:
        print("QUICK MODE: 5 epochs, 15K max CB samples, patience=2")
        TRAINING_CONFIG["num_epochs"] = 5
        TRAINING_CONFIG["early_stopping_patience"] = 2
        for k in TRAINING_CONFIG["max_train_samples"]:
            if TRAINING_CONFIG["max_train_samples"][k] is not None:
                TRAINING_CONFIG["max_train_samples"][k] = 15000
        seeds_to_run = args.seeds
    else:
        seeds_to_run = args.seeds

    all_agg_results = []

    # ─── Task loop ────────────────────────────────────────────
    for task_name in args.tasks:
        print("\n" + "=" * 60)
        print(f"  TASK: {task_name}")
        print("=" * 60)

        # Load data
        if task_name == "humaid_standard":
            train = load_samples(str(samples_dir / "humaid_train.jsonl"))
            dev = load_samples(str(samples_dir / "humaid_dev.jsonl"))
            test = load_samples(str(samples_dir / "humaid_test.jsonl"))
            is_binary = False
            pos_label = ""
            print(f"  Train: {len(train)}, Dev: {len(dev)}, Test: {len(test)}")

        elif task_name == "cb_humanitarian":
            train = load_samples(str(samples_dir / "crisisbench_humanitarian_train.jsonl"))
            dev = load_samples(str(samples_dir / "crisisbench_humanitarian_dev.jsonl"))
            test = load_samples(str(samples_dir / "crisisbench_humanitarian_test.jsonl"))
            is_binary = False
            pos_label = ""
            print(f"  Train: {len(train)}, Dev: {len(dev)}, Test: {len(test)}")

        elif task_name == "cb_informativeness":
            train = load_samples(str(samples_dir / "crisisbench_informativeness_train.jsonl"))
            dev = load_samples(str(samples_dir / "crisisbench_informativeness_dev.jsonl"))
            test = load_samples(str(samples_dir / "crisisbench_informativeness_test.jsonl"))
            is_binary = True
            pos_label = "informative"
            print(f"  Train: {len(train)}, Dev: {len(dev)}, Test: {len(test)}")
        else:
            print(f"  Unknown task: {task_name}, skipping")
            continue

        max_train = TRAINING_CONFIG["max_train_samples"].get(task_name, None)

        for model_key in args.models:
            if model_key not in MODEL_CONFIGS:
                print(f"  Unknown model: {model_key}, skipping")
                continue

            model_config = MODEL_CONFIGS[model_key]
            model_display = model_config["display"]
            print(f"\n  Model: {model_display}")
            print(f"  Seeds: {seeds_to_run}")

            seed_results = []
            for seed in seeds_to_run:
                print(f"    Seed {seed}: Training...", end=" ", flush=True)
                t0 = time.time()

                result = run_single(
                    model_config, model_display, task_name,
                    train, dev, test,
                    max_train=max_train,
                    seed=seed,
                    is_binary=is_binary,
                    positive_label=pos_label,
                )

                elapsed = time.time() - t0
                if is_binary:
                    print(f"F1={result.get('f1', 0):.4f} ({elapsed:.0f}s)")
                else:
                    print(f"Macro-F1={result.get('macro_f1', 0):.4f} CritR={result.get('critical_recall_macro', 0):.4f} ({elapsed:.0f}s)")

                seed_results.append(result)

                # Save per-seed result
                write_json(
                    str(run_dir / f"{task_name}_{model_key}_seed{seed}.json"),
                    result,
                )

            # Aggregate across seeds
            agg = aggregate_across_seeds(seed_results, model_display, task_name, is_binary)
            all_agg_results.append(agg)

            write_json(
                str(run_dir / f"{task_name}_{model_key}_aggregated.json"),
                agg,
            )

            # Print summary
            if is_binary:
                f1_d = agg.get("f1", {})
                print(f"    AGGREGATED: F1={f1_d.get('mean', 0):.4f} ± {f1_d.get('std', 0):.4f}")
            else:
                mf1_d = agg.get("macro_f1", {})
                cr_d = agg.get("critical_recall_macro", {})
                print(f"    AGGREGATED: Macro-F1={mf1_d.get('mean', 0):.4f} ± {mf1_d.get('std', 0):.4f}  "
                      f"CritR={cr_d.get('mean', 0):.4f} ± {cr_d.get('std', 0):.4f}")

    # ─── Build summary table ──────────────────────────────────
    print("\n" + "=" * 60)
    print("  SUMMARY: Neural Baselines")
    print("=" * 60)

    tables_dir = project_root / "outputs" / "tables"
    ensure_dir(str(tables_dir))

    # Build CSV rows
    csv_rows = []
    for agg in all_agg_results:
        row = {
            "model": agg.get("model", ""),
            "task": agg.get("task", ""),
            "num_seeds": agg.get("num_seeds", 0),
            "num_train": agg.get("num_train", 0),
            "num_test": agg.get("num_test", 0),
        }
        # Flatten metric dicts
        for key in ["accuracy", "macro_f1", "weighted_f1",
                     "critical_recall_macro", "critical_recall_weighted",
                     "critical_recall_worst", "f1", "precision", "recall",
                     "false_negative_rate"]:
            if key in agg:
                val = agg[key]
                if isinstance(val, dict):
                    row[key] = val.get("mean", None)
                    row[f"{key}_std"] = val.get("std", None)
                else:
                    row[key] = val
        row["fit_time_s_total"] = agg.get("fit_time_s_total", 0)
        row["gpu_memory_peak_gb"] = agg.get("gpu_memory_peak_gb_max", 0)
        csv_rows.append(row)

    csv_path = tables_dir / "table_neural_baselines.csv"
    write_csv(str(csv_path), csv_rows)
    print(f"  CSV -> {csv_path}")

    # Text summary
    print("\n" + "-" * 85)
    print(f"{'Model':<20} {'Task':<25} {'Macro-F1':>18} {'Crit.Recall':>15} {'F1':>10}")
    print("-" * 85)
    
    for agg in all_agg_results:
        model = agg.get("model", "")
        task = agg.get("task", "")

        mf1 = agg.get("macro_f1", {})
        cr = agg.get("critical_recall_macro", {})
        f1 = agg.get("f1", {})

        mf1_str = f"{mf1.get('mean', 0):.4f}±{mf1.get('std', 0):.4f}" if isinstance(mf1, dict) else "--"
        cr_str = f"{cr.get('mean', 0):.4f}±{cr.get('std', 0):.4f}" if isinstance(cr, dict) else "--"
        f1_str = f"{f1.get('mean', 0):.4f}±{f1.get('std', 0):.4f}" if isinstance(f1, dict) else "--"

        print(f"{model:<20} {task:<25} {mf1_str:>18} {cr_str:>15} {f1_str:>10}")

    print("=" * 60)
    print("  PHASE C COMPLETE")
    print("=" * 60)

    log.log_phase("phase_c", "completed",
                  models=args.models,
                  tasks=args.tasks,
                  num_seeds=len(seeds_to_run),
                  total_runs=len(all_agg_results),
                  )

    return 0


if __name__ == "__main__":
    sys.exit(main())
