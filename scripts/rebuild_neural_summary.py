#!/usr/bin/env python
"""
P0.1: Rebuild complete neural baseline summary table.

Scans outputs/runs/neural_finetune/*_seed*.json, groups by (task, model),
computes mean/std across seeds, and writes:

  1. outputs/runs/neural_finetune/{task}_{model_slug}_aggregated.json
  2. outputs/tables/table_neural_baselines.csv

The table must contain 6 rows:
  - RoBERTa-base × humaid_standard
  - BERTweet-base × humaid_standard
  - RoBERTa-base × cb_humanitarian
  - BERTweet-base × cb_humanitarian
  - RoBERTa-base × cb_informativeness
  - BERTweet-base × cb_informativeness
"""

import json
import math
import os
import sys
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs" / "neural_finetune"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"


def find_seed_files(runs_dir: Path) -> List[Path]:
    """Find all per-seed JSON files (excluding aggregated)."""
    return sorted(
        p for p in runs_dir.glob("*.json")
        if "_seed" in p.name and "_aggregated" not in p.name
    )


def load_seed_data(filepath: Path) -> Dict[str, Any]:
    """Load a single seed JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def model_slug(model_name: str) -> str:
    """Convert model name to filesystem-safe slug."""
    return model_name.lower().replace("-", "_").replace(" ", "_").replace("/", "_")


def compute_mean_std(values: List[float]) -> Dict[str, float]:
    """Compute mean and sample std of a list of values."""
    n = len(values)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    mean = sum(values) / n
    if n == 1:
        std = 0.0
    else:
        var = sum((x - mean) ** 2 for x in values) / (n - 1)
        std = math.sqrt(var)
    return {"mean": round(mean, 4), "std": round(std, 4), "n": n}


def aggregate_seeds(seeds: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate multiple seed results into one summary.

    Returns a dict with mean/std for numeric metrics, and per_seed list.
    """
    if not seeds:
        return {}

    model = seeds[0].get("model", "unknown")
    task = seeds[0].get("task", "unknown")
    num_train = seeds[0].get("num_train", 0)
    num_test = seeds[0].get("num_test", 0)

    result: Dict[str, Any] = {
        "model": model,
        "task": task,
        "num_seeds": len(seeds),
        "num_train": num_train,
        "num_test": num_test,
        "fit_time_s_total": round(sum(s.get("fit_time_s", 0) for s in seeds), 2),
        "gpu_memory_peak_gb_max": round(max(s.get("gpu_memory_peak_gb", 0) for s in seeds), 2),
    }

    # Detect binary vs multi-class
    has_f1 = all("f1" in s for s in seeds)
    has_macro_f1 = all("macro_f1" in s for s in seeds)

    if has_f1:
        for metric in ["f1", "precision", "recall", "false_negative_rate"]:
            vals = [s.get(metric, float("nan")) for s in seeds if metric in s]
            if vals:
                result[metric] = compute_mean_std(vals)

    if has_macro_f1:
        for metric in [
            "accuracy", "macro_f1", "weighted_f1",
            "critical_recall_macro", "critical_recall_weighted", "critical_recall_worst",
        ]:
            vals = [s.get(metric, float("nan")) for s in seeds if metric in s]
            if vals:
                result[metric] = compute_mean_std(vals)

    # Per-seed data (without per_class for brevity)
    result["per_seed"] = [
        {k: v for k, v in s.items() if k != "per_class"}
        for s in seeds
    ]

    return result


def build_csv_rows(all_aggregated: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build flat rows for the neural baselines CSV.
    Handles both binary (f1-based) and multi-class (macro_f1-based) tasks.
    """
    rows = []
    for agg in all_aggregated:
        row = {
            "model": agg["model"],
            "task": agg["task"],
            "num_seeds": agg["num_seeds"],
            "num_train": agg["num_train"],
            "num_test": agg["num_test"],
            "fit_time_s_total": agg.get("fit_time_s_total", 0),
            "gpu_memory_peak_gb": agg.get("gpu_memory_peak_gb_max", 0),
        }

        # Binary metrics
        for metric in ["f1", "precision", "recall", "false_negative_rate"]:
            if metric in agg:
                row[metric] = agg[metric]["mean"]
                row[f"{metric}_std"] = agg[metric]["std"]

        # Multi-class metrics
        for metric in [
            "accuracy", "macro_f1", "weighted_f1",
            "critical_recall_macro", "critical_recall_weighted", "critical_recall_worst",
        ]:
            if metric in agg:
                row[metric] = agg[metric]["mean"]
                row[f"{metric}_std"] = agg[metric]["std"]

        rows.append(row)
    return rows


def write_csv(filepath: str, rows: List[Dict[str, Any]]):
    """Write list of dicts to TSV-style CSV."""
    if not rows:
        return

    # Collect all keys from all rows to handle mixed binary/multi-class columns
    all_keys = []
    seen = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                all_keys.append(k)
                seen.add(k)

    with open(filepath, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(all_keys) + "\n")
        for row in rows:
            vals = [str(row.get(k, "")) for k in all_keys]
            f.write("\t".join(vals) + "\n")


def main():
    runs_dir = RUNS_DIR
    tables_dir = TABLES_DIR
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Find and group seed files
    seed_files = find_seed_files(runs_dir)
    if not seed_files:
        print("ERROR: No seed files found in", runs_dir)
        return 1

    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for fp in seed_files:
        data = load_seed_data(fp)
        key = (data.get("task", "unknown"), data.get("model", "unknown"))
        grouped[key].append(data)

    print(f"Found {len(seed_files)} seed files across {len(grouped)} (task, model) groups.")

    # 2. Aggregate per group and write aggregated JSONs
    all_aggregated = []
    for (task, model), seeds in sorted(grouped.items()):
        print(f"  {task} × {model}: {len(seeds)} seeds")
        agg = aggregate_seeds(seeds)
        all_aggregated.append(agg)

        # Write aggregated JSON
        slug = model_slug(model)
        agg_path = runs_dir / f"{task}_{slug}_aggregated.json"
        with open(agg_path, "w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2, ensure_ascii=False)
        print(f"    -> {agg_path.name} (num_seeds={agg['num_seeds']})")

    # 3. Build and write CSV table
    rows = build_csv_rows(all_aggregated)
    csv_path = tables_dir / "table_neural_baselines.csv"
    write_csv(str(csv_path), rows)
    print(f"\nCSV written: {csv_path} ({len(rows)} rows)")

    # 4. Validation
    expected_count = 6  # 2 models × 3 tasks
    if len(rows) == expected_count:
        print(f"[OK] Table has expected {expected_count} rows.")
    else:
        print(f"[WARN] Table has {len(rows)} rows (expected {expected_count}).")

    # Check CB humanitarian values
    for row in rows:
        if row["task"] == "cb_humanitarian" and row["model"] == "RoBERTa-base":
            mf1 = row.get("macro_f1", "N/A")
            print(f"  CB humanitarian RoBERTa macro_f1 = {mf1} (expected ~0.7459)")
        if row["task"] == "cb_humanitarian" and "BERTweet" in row["model"]:
            mf1 = row.get("macro_f1", "N/A")
            print(f"  CB humanitarian BERTweet macro_f1 = {mf1} (expected ~0.6936)")

    # Print summary
    print("\n-- Neural Baselines Table --")
    for row in rows:
        mf1 = row.get("macro_f1", row.get("f1", "N/A"))
        print(f"  {row['model']:<20} {row['task']:<25} "
              f"F1={mf1}  seeds={row['num_seeds']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
