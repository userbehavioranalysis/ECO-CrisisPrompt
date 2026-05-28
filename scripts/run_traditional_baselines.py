#!/usr/bin/env python
"""
Phase B: Traditional ML Baselines

Runs majority, TF-IDF+LR, and TF-IDF+SVM on:
    1. HumAID standard split
    2. HumAID event-held-out splits (all 11)
    3. CrisisBench humanitarian
    4. CrisisBench informativeness

Outputs:
    outputs/runs/traditional_ml/*.json
    outputs/tables/table_traditional_baselines.csv
"""

import argparse
import json
import sys
import time
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CrisisSample, CRITICAL_CLASSES
from src.baselines.traditional_ml import (
    MajorityBaseline,
    TfidfLogisticRegression,
    TfidfLinearSVM,
)
from src.evaluation.metrics import (
    compute_metrics,
    compute_binary_metrics,
)
from src.utils.io import read_jsonl, write_json, write_csv, ensure_dir
from src.utils.logging import ExperimentLogger


def load_samples_from_jsonl(filepath: str) -> List[CrisisSample]:
    """Load CrisisSample objects from JSONL."""
    samples = []
    for d in read_jsonl(filepath):
        try:
            s = CrisisSample(**d)
            samples.append(s)
        except Exception as e:
            # Skip malformed entries silently in production
            pass
    return samples


def get_texts_and_labels(samples: List[CrisisSample]) -> Tuple[List[str], List[str]]:
    """Extract texts and labels from samples."""
    texts = [s.text for s in samples]
    labels = [s.label for s in samples]
    return texts, labels


def run_single_experiment(
    model_name: str,
    model,
    train_samples: List[CrisisSample],
    dev_samples: List[CrisisSample],
    test_samples: List[CrisisSample],
    is_binary: bool = False,
    positive_label: str = "informative",
) -> Dict[str, Any]:
    """Run a single model evaluation and return metrics."""
    t0 = time.time()

    # Extract data
    train_texts, train_labels = get_texts_and_labels(train_samples)
    test_texts, test_labels = get_texts_and_labels(test_samples)

    # Fit
    model.fit(train_texts, train_labels)
    fit_time = time.time() - t0

    # Predict
    t1 = time.time()
    preds = model.predict(test_texts)
    infer_time = time.time() - t1

    # Compute metrics
    if is_binary:
        metrics = compute_binary_metrics(test_labels, preds, positive_label=positive_label)
        result = {
            "model": model_name,
            "fit_time_s": round(fit_time, 2),
            "infer_time_s": round(infer_time, 2),
            "num_train": len(train_samples),
            "num_test": len(test_samples),
            **metrics,
        }
    else:
        all_labels = sorted(set(s.label for s in train_samples + test_samples))
        metrics = compute_metrics(test_labels, preds, labels=all_labels)
        result = {
            "model": model_name,
            "fit_time_s": round(fit_time, 2),
            "infer_time_s": round(infer_time, 2),
            "num_train": len(train_samples),
            "num_test": len(test_samples),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "critical_recall_macro": metrics["critical_recall_macro"],
            "critical_recall_weighted": metrics["critical_recall_weighted"],
            "critical_recall_worst": metrics["critical_recall_worst"],
            "per_class": metrics["per_class"],
        }

    return result


def run_event_heldout_experiment(
    model_name: str,
    model_factory,
    all_samples: List[CrisisSample],
    splits: Dict[str, Dict],
) -> List[Dict[str, Any]]:
    """Run model on all event-held-out splits."""
    id_to_sample = {s.id: s for s in all_samples}
    results = []

    for heldout_event, split_info in splits.items():
        train_ids = split_info["train"]
        dev_ids = split_info["dev"]
        test_ids = split_info["test"]

        train_samples = [id_to_sample[i] for i in train_ids if i in id_to_sample]
        test_samples = [id_to_sample[i] for i in test_ids if i in id_to_sample]

        if not train_samples or not test_samples:
            continue

        model = model_factory()
        result = run_single_experiment(
            model_name, model,
            train_samples, [], test_samples,  # no dev set for traditional ML
        )
        result["heldout_event"] = heldout_event
        result["num_train_events"] = len(split_info.get("train_events", []))
        results.append(result)

    return results


def make_model_factory(model_type: str, seed: int = 42):
    """Create a factory function for a given model type."""
    if model_type == "majority":
        return lambda: MajorityBaseline()
    elif model_type == "tfidf_lr":
        return lambda: TfidfLogisticRegression(random_state=seed)
    elif model_type == "tfidf_svm":
        return lambda: TfidfLinearSVM(random_state=seed)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def build_summary_table(all_results: List[Dict]) -> List[Dict]:
    """Build a flat summary table from all results."""
    rows = []
    for r in all_results:
        row = {
            "model": r.get("model", ""),
            "task": r.get("task", ""),
            "heldout_event": r.get("heldout_event", ""),
            "num_train": r.get("num_train", 0),
            "num_test": r.get("num_test", 0),
            "fit_time_s": r.get("fit_time_s", 0),
            "infer_time_s": r.get("infer_time_s", 0),
        }
        # Add metric columns
        for key in ["accuracy", "macro_f1", "weighted_f1",
                     "critical_recall_macro", "critical_recall_weighted",
                     "critical_recall_worst", "f1", "precision", "recall",
                     "false_negative_rate"]:
            if key in r:
                row[key] = round(r[key], 4) if isinstance(r[key], float) else r[key]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run traditional ML baselines")
    parser.add_argument("--models", nargs="+", default=["majority", "tfidf_lr", "tfidf_svm"],
                        help="Models to run")
    parser.add_argument("--tasks", nargs="+",
                        default=["humaid_standard", "humaid_heldout", "cb_humanitarian", "cb_informativeness"],
                        help="Tasks to run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="outputs/runs/traditional_ml",
                        help="Output directory for run results")
    parser.add_argument("--samples-dir", type=str, default="outputs/samples",
                        help="Directory containing JSONL samples")
    parser.add_argument("--splits-dir", type=str, default="outputs/splits/humaid_leave_one_event",
                        help="Directory containing event-held-out split files")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    samples_dir = project_root / args.samples_dir
    splits_dir = project_root / args.splits_dir
    run_dir = project_root / args.output_dir
    ensure_dir(str(run_dir))

    log = ExperimentLogger(str(project_root / "outputs" / "stats"), "phase_b_traditional")

    all_results = []
    all_tables = []

    # ─── Task 1: HumAID Standard Split ───────────────────────
    if "humaid_standard" in args.tasks:
        print("\n" + "=" * 60)
        print("  TASK: HumAID Standard Split")
        print("=" * 60)

        humaid_train = load_samples_from_jsonl(str(samples_dir / "humaid_train.jsonl"))
        humaid_dev = load_samples_from_jsonl(str(samples_dir / "humaid_dev.jsonl"))
        humaid_test = load_samples_from_jsonl(str(samples_dir / "humaid_test.jsonl"))
        print(f"  Train: {len(humaid_train)}, Dev: {len(humaid_dev)}, Test: {len(humaid_test)}")

        for model_name in args.models:
            print(f"\n  Running {model_name}...")
            model = make_model_factory(model_name, args.seed)()
            result = run_single_experiment(model_name, model,
                                           humaid_train, humaid_dev, humaid_test)
            result["task"] = "humaid_standard"
            all_results.append(result)
            all_tables.append(result)

            # Save individual result
            write_json(str(run_dir / f"humaid_standard_{model_name}.json"), result)

            print(f"    Accuracy: {result.get('accuracy', 'N/A'):.4f}")
            print(f"    Macro-F1: {result.get('macro_f1', 'N/A'):.4f}")
            print(f"    Critical Recall: {result.get('critical_recall_macro', 'N/A'):.4f}")

    # ─── Task 2: HumAID Event-Held-Out ────────────────────────
    if "humaid_heldout" in args.tasks:
        print("\n" + "=" * 60)
        print("  TASK: HumAID Event-Held-Out")
        print("=" * 60)

        # Load all HumAID samples for ID mapping
        all_humaid = (
            load_samples_from_jsonl(str(samples_dir / "humaid_train.jsonl")) +
            load_samples_from_jsonl(str(samples_dir / "humaid_dev.jsonl")) +
            load_samples_from_jsonl(str(samples_dir / "humaid_test.jsonl"))
        )

        # Load split files
        split_files = sorted(splits_dir.glob("holdout_*.json"))
        splits = {}
        for sf in split_files:
            with open(sf, "r") as f:
                split_data = json.load(f)
                heldout = split_data["heldout_event"]
                splits[heldout] = split_data

        print(f"  Loaded {len(splits)} event-held-out splits")

        for model_name in args.models:
            print(f"\n  Running {model_name} on all held-out splits...")
            results = run_event_heldout_experiment(
                model_name, make_model_factory(model_name, args.seed),
                all_humaid, splits,
            )

            # Aggregate across held-out events
            macro_f1s = [r["macro_f1"] for r in results]
            critic_recalls = [r.get("critical_recall_macro", 0) for r in results]

            agg = {
                "model": model_name,
                "task": "humaid_heldout",
                "num_splits": len(results),
                "macro_f1_mean": float(np.mean(macro_f1s)),
                "macro_f1_std": float(np.std(macro_f1s)),
                "macro_f1_worst": float(min(macro_f1s)),
                "critical_recall_mean": float(np.mean(critic_recalls)),
                "critical_recall_worst": float(min(critic_recalls)),
                "per_split": results,
                "fit_time_total_s": round(sum(r.get("fit_time_s", 0) for r in results), 2),
            }
            all_results.append(agg)
            all_tables.extend(results)

            write_json(str(run_dir / f"humaid_heldout_{model_name}.json"), agg)

            print(f"    Avg Macro-F1: {agg['macro_f1_mean']:.4f} ± {agg['macro_f1_std']:.4f}")
            print(f"    Worst Macro-F1: {agg['macro_f1_worst']:.4f}")
            print(f"    Avg Critical Recall: {agg['critical_recall_mean']:.4f}")

    # ─── Task 3: CrisisBench Humanitarian ─────────────────────
    if "cb_humanitarian" in args.tasks:
        print("\n" + "=" * 60)
        print("  TASK: CrisisBench Humanitarian")
        print("=" * 60)

        cb_hum_train = load_samples_from_jsonl(str(samples_dir / "crisisbench_humanitarian_train.jsonl"))
        cb_hum_dev = load_samples_from_jsonl(str(samples_dir / "crisisbench_humanitarian_dev.jsonl"))
        cb_hum_test = load_samples_from_jsonl(str(samples_dir / "crisisbench_humanitarian_test.jsonl"))
        print(f"  Train: {len(cb_hum_train)}, Dev: {len(cb_hum_dev)}, Test: {len(cb_hum_test)}")

        for model_name in args.models:
            print(f"\n  Running {model_name}...")
            model = make_model_factory(model_name, args.seed)()
            result = run_single_experiment(model_name, model,
                                           cb_hum_train, cb_hum_dev, cb_hum_test)
            result["task"] = "cb_humanitarian"
            all_results.append(result)
            all_tables.append(result)

            write_json(str(run_dir / f"cb_humanitarian_{model_name}.json"), result)

            print(f"    Accuracy: {result.get('accuracy', 'N/A'):.4f}")
            print(f"    Macro-F1: {result.get('macro_f1', 'N/A'):.4f}")
            print(f"    Critical Recall: {result.get('critical_recall_macro', 'N/A'):.4f}")

    # ─── Task 4: CrisisBench Informativeness ──────────────────
    if "cb_informativeness" in args.tasks:
        print("\n" + "=" * 60)
        print("  TASK: CrisisBench Informativeness")
        print("=" * 60)

        cb_info_train = load_samples_from_jsonl(str(samples_dir / "crisisbench_informativeness_train.jsonl"))
        cb_info_dev = load_samples_from_jsonl(str(samples_dir / "crisisbench_informativeness_dev.jsonl"))
        cb_info_test = load_samples_from_jsonl(str(samples_dir / "crisisbench_informativeness_test.jsonl"))
        print(f"  Train: {len(cb_info_train)}, Dev: {len(cb_info_dev)}, Test: {len(cb_info_test)}")

        for model_name in args.models:
            print(f"\n  Running {model_name}...")
            model = make_model_factory(model_name, args.seed)()
            result = run_single_experiment(
                model_name, model,
                cb_info_train, cb_info_dev, cb_info_test,
                is_binary=True, positive_label="informative",
            )
            result["task"] = "cb_informativeness"
            all_results.append(result)
            all_tables.append(result)

            write_json(str(run_dir / f"cb_informativeness_{model_name}.json"), result)

            print(f"    F1: {result.get('f1', 'N/A'):.4f}")
            print(f"    Precision: {result.get('precision', 'N/A'):.4f}")
            print(f"    Recall: {result.get('recall', 'N/A'):.4f}")
            print(f"    FNR: {result.get('false_negative_rate', 'N/A'):.4f}")

    # ─── Build summary table ──────────────────────────────────
    print("\n" + "=" * 60)
    print("  BUILDING SUMMARY TABLE")
    print("=" * 60)

    summary_rows = build_summary_table(all_tables)
    tables_dir = project_root / "outputs" / "tables"
    ensure_dir(str(tables_dir))

    # Write CSV
    csv_path = tables_dir / "table_traditional_baselines.csv"
    if summary_rows:
        write_csv(str(csv_path), summary_rows)
        print(f"  Summary table -> {csv_path}")

    # Also output a readable text summary
    print("\n" + "-" * 90)
    print(f"{'Model':<20} {'Task':<28} {'Macro-F1':>10} {'Acc':>10} {'Crit.Recall':>12} {'F1':>10}")
    print("-" * 90)
    for r in all_results:
        model = r.get("model", "")
        task = r.get("task", "")

        # Handle event-held-out aggregates (different keys)
        if task == "humaid_heldout":
            mf1_mean = r.get("macro_f1_mean")
            mf1_worst = r.get("macro_f1_worst")
            cr_mean = r.get("critical_recall_mean")
            if mf1_mean is not None:
                print(f"{model:<20} {'  heldout-avg':<28} {mf1_mean:>10.4f} {'--':>10} {cr_mean:>12.4f} {'--':>10}")
            if mf1_worst is not None:
                print(f"{model:<20} {'  heldout-worst':<28} {mf1_worst:>10.4f} {'--':>10} {'--':>12} {'--':>10}")
            continue

        mf1 = r.get("macro_f1", r.get("f1", None))
        acc = r.get("accuracy", None)
        cr = r.get("critical_recall_macro", None)
        bin_f1 = r.get("f1", None)  # for binary tasks

        mf1_str = f"{mf1:.4f}" if mf1 is not None else "--"
        acc_str = f"{acc:.4f}" if acc is not None else "--"
        cr_str = f"{cr:.4f}" if cr is not None else "--"
        f1_str = f"{bin_f1:.4f}" if bin_f1 is not None else "--"

        print(f"{model:<20} {task:<28} {mf1_str:>10} {acc_str:>10} {cr_str:>12} {f1_str:>10}")

    print("=" * 60)
    print("  PHASE B COMPLETE")
    print("=" * 60)

    # Log
    log.log_phase("phase_b", "completed",
                  models=args.models,
                  tasks=args.tasks,
                  total_experiments=len(all_results),
                  )

    return 0


if __name__ == "__main__":
    sys.exit(main())
