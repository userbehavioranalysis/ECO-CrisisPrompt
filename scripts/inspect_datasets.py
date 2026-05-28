#!/usr/bin/env python
"""
E1: Dataset Inspection and Statistics

Reads HumAID and CrisisBench datasets, outputs:
    1. Unified JSONL sample files under outputs/samples/
    2. Label distribution CSVs under outputs/stats/
    3. Event distribution CSVs under outputs/stats/
    4. Class imbalance report under outputs/stats/
    5. Event-held-out split files under outputs/splits/

Usage:
    python scripts/inspect_datasets.py                    # read-only stats
    python scripts/inspect_datasets.py --write-jsonl       # also write JSONL
    python scripts/inspect_datasets.py --write-splits      # also write event splits
    python scripts/inspect_datasets.py --all               # do everything
    python scripts/inspect_datasets.py --smoke N           # print N smoke-test samples
"""

import argparse
import os
import sys
from pathlib import Path
from collections import Counter
from typing import List, Dict

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import (
    CrisisSample,
    TaskType,
    DatasetType,
    CRITICAL_CLASSES,
    is_critical_class,
    HUMAID_LABEL_MAP,
    CRISISBENCH_HUMANITARIAN_LABEL_MAP,
)
from src.datasets.humaid_adapter import HumAIDAdapter
from src.datasets.crisisbench_adapter import CrisisBenchAdapter
from src.datasets.splits import build_leave_one_event_out, summarize_event_heldout_splits
from src.utils.io import ensure_dir, write_jsonl, write_json, write_csv
from src.utils.logging import ExperimentLogger


def compute_label_distribution(samples: List[CrisisSample]) -> Dict[str, int]:
    return dict(Counter(s.label for s in samples))


def compute_event_distribution(samples: List[CrisisSample]) -> Dict[str, int]:
    return dict(Counter(s.event for s in samples if s.event))


def compute_class_imbalance_report(
    samples: List[CrisisSample],
    dataset_name: str,
) -> str:
    """Generate markdown class imbalance report."""
    label_counts = compute_label_distribution(samples)
    total = sum(label_counts.values())
    if total == 0:
        return f"# {dataset_name} Class Imbalance Report\n\nNo samples."

    sorted_labels = sorted(label_counts.items(), key=lambda x: -x[1])

    lines = [
        f"# {dataset_name} Class Imbalance Report",
        "",
        f"Total samples: {total}",
        f"Number of classes: {len(label_counts)}",
        "",
        "| Label | Count | Percentage | Critical | Rare (<5%) |",
        "|---|---|---|---|---|",
    ]

    for label, count in sorted_labels:
        pct = 100 * count / total
        is_critical = "YES" if is_critical_class(label) else ""
        is_rare = "YES" if pct < 5 else ""
        lines.append(f"| {label} | {count} | {pct:.1f}% | {is_critical} | {is_rare} |")

    # Summary
    majority_label = sorted_labels[0][0]
    minority_label = sorted_labels[-1][0]
    ratio = sorted_labels[0][1] / max(sorted_labels[-1][1], 1)

    lines.extend([
        "",
        f"**Majority class**: {majority_label} ({sorted_labels[0][1]}, {100*sorted_labels[0][1]/total:.1f}%)",
        f"**Minority class**: {minority_label} ({sorted_labels[-1][1]}, {100*sorted_labels[-1][1]/total:.1f}%)",
        f"**Imbalance ratio**: {ratio:.1f}:1",
    ])

    return "\n".join(lines)


def write_distribution_csv(dist: Dict[str, int], filepath: str, col_name: str = "label"):
    """Write a distribution dict to CSV."""
    rows = [
        {col_name: k, "count": v}
        for k, v in sorted(dist.items(), key=lambda x: -x[1])
    ]
    write_csv(filepath, rows)


def main():
    parser = argparse.ArgumentParser(description="Inspect crisis datasets")
    parser.add_argument("--write-jsonl", action="store_true", help="Write unified JSONL files")
    parser.add_argument("--write-stats", action="store_true", help="Write statistics files")
    parser.add_argument("--write-splits", action="store_true", help="Write event-held-out splits")
    parser.add_argument("--all", action="store_true", help="Do everything")
    parser.add_argument("--smoke", type=int, default=0, help="Print N smoke-test samples per split")
    args = parser.parse_args()

    do_all = args.all
    do_jsonl = args.write_jsonl or do_all
    do_stats = args.write_stats or do_all
    do_splits = args.write_splits or do_all
    do_smoke = args.smoke > 0

    project_root = Path(__file__).resolve().parent.parent
    humaid_dir = project_root / "datasets" / "humaid" / "events_set1"
    crisisbench_dir = project_root / "datasets" / "crisisbench" / "data"
    output_dir = project_root / "outputs"

    log = ExperimentLogger(str(output_dir / "stats"), "phase_a_data")

    # ─── Load data ───────────────────────────────────────────
    print("=" * 60)
    print("  PHASE A: DATA INSPECTION")
    print("=" * 60)

    print("\n[1/4] Loading HumAID...")
    humaid = HumAIDAdapter(str(humaid_dir))
    print(f"  Events found: {len(humaid.events)} -> {humaid.events}")
    humaid_samples = humaid.read_all_splits()

    for split in ["train", "dev", "test"]:
        n = len(humaid_samples[split])
        print(f"  HumAID {split}: {n} samples")

    print("\n[2/4] Loading CrisisBench...")
    cb = CrisisBenchAdapter(str(crisisbench_dir))

    cb_hum_samples = {}
    cb_info_samples = {}
    for split in ["train", "dev", "test"]:
        cb_hum_samples[split] = cb.read_humanitarian_split(split)
        cb_info_samples[split] = cb.read_informativeness_split(split)
        print(f"  CrisisBench humanitarian {split}: {len(cb_hum_samples[split])} samples")
        print(f"  CrisisBench informativeness {split}: {len(cb_info_samples[split])} samples")

    # ─── Write JSONL samples ─────────────────────────────────
    if do_jsonl:
        print("\n[3/4] Writing JSONL samples...")
        samples_dir = output_dir / "samples"
        ensure_dir(str(samples_dir))

        # HumAID
        for split in ["train", "dev", "test"]:
            out_path = samples_dir / f"humaid_{split}.jsonl"
            write_jsonl(str(out_path), [s.to_dict() for s in humaid_samples[split]])
            print(f"  Wrote {len(humaid_samples[split])} samples -> {out_path}")

        # CrisisBench humanitarian
        for split in ["train", "dev", "test"]:
            out_path = samples_dir / f"crisisbench_humanitarian_{split}.jsonl"
            write_jsonl(str(out_path), [s.to_dict() for s in cb_hum_samples[split]])
            print(f"  Wrote {len(cb_hum_samples[split])} samples -> {out_path}")

        # CrisisBench informativeness
        for split in ["train", "dev", "test"]:
            out_path = samples_dir / f"crisisbench_informativeness_{split}.jsonl"
            write_jsonl(str(out_path), [s.to_dict() for s in cb_info_samples[split]])
            print(f"  Wrote {len(cb_info_samples[split])} samples -> {out_path}")

    # ─── Write statistics ────────────────────────────────────
    if do_stats:
        print("\n[3/4] Computing statistics...")
        stats_dir = output_dir / "stats"
        ensure_dir(str(stats_dir))

        # HumAID label distribution
        for split in ["train", "dev", "test"]:
            dist = compute_label_distribution(humaid_samples[split])
            write_distribution_csv(dist, str(stats_dir / f"humaid_label_distribution_{split}.csv"))
            print(f"  HumAID {split} label dist: {len(dist)} classes, total={sum(dist.values())}")

        # HumAID event distribution
        all_humaid = humaid_samples["train"] + humaid_samples["dev"] + humaid_samples["test"]
        event_dist = compute_event_distribution(all_humaid)
        write_distribution_csv(event_dist, str(stats_dir / "humaid_event_distribution.csv"), "event")
        print(f"  HumAID event dist: {len(event_dist)} events")

        # CrisisBench humanitarian label distribution
        for split in ["train", "dev", "test"]:
            dist = compute_label_distribution(cb_hum_samples[split])
            write_distribution_csv(dist, str(stats_dir / f"crisisbench_humanitarian_label_distribution_{split}.csv"))
            print(f"  CB humanitarian {split} label dist: {len(dist)} classes, total={sum(dist.values())}")

        # CrisisBench informativeness label distribution
        for split in ["train", "dev", "test"]:
            dist = compute_label_distribution(cb_info_samples[split])
            write_distribution_csv(dist, str(stats_dir / f"crisisbench_informativeness_label_distribution_{split}.csv"))
            print(f"  CB informativeness {split} label dist: {len(dist)} classes, total={sum(dist.values())}")

        # Class imbalance reports
        for name, samples in [
            ("humaid", all_humaid),
            ("crisisbench_humanitarian", cb_hum_samples["train"] + cb_hum_samples["dev"] + cb_hum_samples["test"]),
            ("crisisbench_informativeness", cb_info_samples["train"] + cb_info_samples["dev"] + cb_info_samples["test"]),
        ]:
            report = compute_class_imbalance_report(samples, name)
            out_path = stats_dir / f"class_imbalance_{name}.md"
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(report)
            print(f"  Imbalance report -> {out_path}")

        # Combined class imbalance report
        combined_report_parts = []
        for name, samples in [
            ("HumAID", all_humaid),
            ("CrisisBench Humanitarian", cb_hum_samples["train"] + cb_hum_samples["dev"] + cb_hum_samples["test"]),
            ("CrisisBench Informativeness", cb_info_samples["train"] + cb_info_samples["dev"] + cb_info_samples["test"]),
        ]:
            combined_report_parts.append(compute_class_imbalance_report(samples, name))
            combined_report_parts.append("\n---\n")

        combined_path = stats_dir / "class_imbalance_report.md"
        with open(combined_path, "w", encoding="utf-8") as f:
            f.write("\n".join(combined_report_parts))
        print(f"  Combined imbalance report -> {combined_path}")

    # ─── Event-held-out splits ───────────────────────────────
    if do_splits:
        print("\n[4/4] Building event-held-out splits...")
        splits_dir = output_dir / "splits" / "humaid_leave_one_event"
        ensure_dir(str(splits_dir))

        splits = build_leave_one_event_out(all_humaid)

        # Build id-to-sample mapping
        id_to_sample = {s.id: s for s in all_humaid}

        # Write each split
        for heldout_event, split_info in splits.items():
            out_path = splits_dir / f"holdout_{heldout_event}.json"
            write_json(str(out_path), split_info)

        # Summary
        summary = summarize_event_heldout_splits(splits, id_to_sample)
        summary_path = output_dir / "stats" / "event_heldout_summary.csv"
        write_csv(str(summary_path), summary)

        print(f"  Created {len(splits)} leave-one-event-out splits")
        print(f"  Summary -> {summary_path}")

        # Log event heldout stats
        for row in summary:
            print(f"    {row['heldout_event']}: test={row['test_size']}, "
                  f"critical={row['test_critical_class_count']}, "
                  f"has_critical={row['has_critical_class_samples']}")

    # ─── Smoke test ───────────────────────────────────────────
    if do_smoke:
        n = args.smoke
        print(f"\n{'=' * 60}")
        print(f"  SMOKE TEST: {n} samples per split")
        print(f"{'=' * 60}")

        all_splits = [
            ("HumAID train", humaid_samples["train"][:n]),
            ("HumAID dev", humaid_samples["dev"][:n]),
            ("HumAID test", humaid_samples["test"][:n]),
            ("CB humanitarian train", cb_hum_samples["train"][:n]),
            ("CB humanitarian dev", cb_hum_samples["dev"][:n]),
            ("CB humanitarian test", cb_hum_samples["test"][:n]),
            ("CB informativeness train", cb_info_samples["train"][:n]),
            ("CB informativeness dev", cb_info_samples["dev"][:n]),
            ("CB informativeness test", cb_info_samples["test"][:n]),
        ]

        total_ok = 0
        total_fail = 0
        for name, samples in all_splits:
            ok = 0
            for s in samples:
                if s.text and s.label:
                    ok += 1
            fail = len(samples) - ok
            total_ok += ok
            total_fail += fail
            status = "PASS" if fail == 0 else f"WARN ({fail} empty)"
            print(f"  {name}: {ok}/{len(samples)} valid [{status}]")
            if samples and ok > 0:
                s0 = samples[0]
                print(f"    Sample: text='{s0.text[:80]}...' label='{s0.label}' event='{s0.event}'")

        print(f"\n  TOTAL: {total_ok} valid, {total_fail} invalid across {sum(len(s[1]) for s in all_splits)} samples")

    # ─── Final summary ────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  PHASE A COMPLETE")
    print(f"{'=' * 60}")
    print(f"  HumAID:        train={len(humaid_samples['train'])}, "
          f"dev={len(humaid_samples['dev'])}, test={len(humaid_samples['test'])}")
    print(f"  CB hum:        train={len(cb_hum_samples['train'])}, "
          f"dev={len(cb_hum_samples['dev'])}, test={len(cb_hum_samples['test'])}")
    print(f"  CB info:       train={len(cb_info_samples['train'])}, "
          f"dev={len(cb_info_samples['dev'])}, test={len(cb_info_samples['test'])}")

    # Data integrity checks
    issues = []
    # Check we have critical classes
    humaid_labels = set(s.label for s in all_humaid)
    critical_present = set(CRITICAL_CLASSES) & humaid_labels
    if len(critical_present) < 3:
        issues.append(f"Only {len(critical_present)} critical classes found in HumAID: {critical_present}")
    print(f"  Critical classes found: {len(critical_present)}/6 -> {sorted(critical_present)}")

    if issues:
        print("\n  [ISSUES]")
        for issue in issues:
            print(f"    - {issue}")
    else:
        print("  [OK] No data integrity issues detected.")

    log.log_phase("phase_a", "completed",
                  humaid_train=len(humaid_samples["train"]),
                  humaid_dev=len(humaid_samples["dev"]),
                  humaid_test=len(humaid_samples["test"]),
                  cb_hum_train=len(cb_hum_samples["train"]),
                  cb_hum_dev=len(cb_hum_samples["dev"]),
                  cb_hum_test=len(cb_hum_samples["test"]),
                  cb_info_train=len(cb_info_samples["train"]),
                  cb_info_dev=len(cb_info_samples["dev"]),
                  cb_info_test=len(cb_info_samples["test"]),
                  humaid_events=len(humaid.events),
                  critical_classes_found=len(critical_present),
                  jsonl_written=do_jsonl,
                  stats_written=do_stats,
                  splits_written=do_splits,
                  )

    return 0


if __name__ == "__main__":
    sys.exit(main())
