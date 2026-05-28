#!/usr/bin/env python
"""
Generate before/after error taxonomy tables and paper-ready case notes.

The script compares a baseline prediction file with ECO-CrisisPrompt on aligned
sample ids. It summarizes error taxonomy shifts and selects cases where the
baseline was wrong and ECO is correct.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CRITICAL_CLASSES
from src.optimizers.eco_crisis_prompt import classify_error
from src.utils.io import ensure_dir, read_jsonl


PROJECT_ROOT = Path(__file__).resolve().parent.parent


DEFAULT_COMPARISONS = {
    "humaid_standard": {
        "baseline_name": "zero_shot",
        "baseline": "outputs/runs/llm_baselines/humaid_standard_zero_shot_predictions.jsonl",
        "eco": "outputs/runs/eco_crisisprompt/eco_crisisprompt/humaid_standard_predictions.jsonl",
    },
    "cb_humanitarian": {
        "baseline_name": "zero_shot",
        "baseline": "outputs/runs/llm_baselines/cb_humanitarian_zero_shot_predictions.jsonl",
        "eco": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_humanitarian_predictions.jsonl",
    },
    "cb_informativeness": {
        "baseline_name": "zero_shot",
        "baseline": "outputs/runs/llm_baselines/cb_informativeness_zero_shot_predictions.jsonl",
        "eco": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_informativeness_predictions.jsonl",
    },
}


def load_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = {}
    for row in read_jsonl(str(path)):
        sample_id = row.get("id")
        if sample_id:
            rows[sample_id] = row
    return rows


def pred_label(row: Dict[str, Any]) -> str:
    return row.get("pred_label", row.get("label", ""))


def taxonomy_for(row: Dict[str, Any]) -> str:
    gold = row.get("gold_label", "")
    pred = pred_label(row)
    if gold == pred:
        return "correct"
    return classify_error(
        gold_label=gold,
        pred_label=pred,
        text=row.get("text", ""),
        is_uncertain=bool(row.get("uncertain", False)),
        parse_success=bool(row.get("parse_success", True)),
    )


def write_table(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(str(path.parent))
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def safe_text(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate ECO error analysis cases")
    parser.add_argument("--tasks", nargs="+", default=["humaid_standard", "cb_humanitarian", "cb_informativeness"])
    parser.add_argument("--cases-per-type", type=int, default=3)
    parser.add_argument("--output-md", default="outputs/cases/error_cases.md")
    args = parser.parse_args()

    summary_rows: List[Dict[str, Any]] = []
    case_groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for task in args.tasks:
        cfg = DEFAULT_COMPARISONS[task]
        baseline_rows = load_rows(PROJECT_ROOT / cfg["baseline"])
        eco_rows = load_rows(PROJECT_ROOT / cfg["eco"])
        common_ids = sorted(set(baseline_rows) & set(eco_rows))

        before_counter: Counter[str] = Counter()
        after_counter: Counter[str] = Counter()
        support_counter: Counter[str] = Counter()

        for sample_id in common_ids:
            base = baseline_rows[sample_id]
            eco = eco_rows[sample_id]
            base_type = taxonomy_for(base)
            eco_type = taxonomy_for(eco)
            before_counter[base_type] += 1
            after_counter[eco_type] += 1
            support_counter[base_type] += 1

            if base_type != "correct" and eco_type == "correct":
                if len(case_groups[task][base_type]) < args.cases_per_type:
                    case_groups[task][base_type].append(
                        {
                            "id": sample_id,
                            "text": base.get("text", ""),
                            "gold": base.get("gold_label", ""),
                            "baseline_pred": pred_label(base),
                            "eco_pred": pred_label(eco),
                            "error_type": base_type,
                            "baseline_rationale": base.get("rationale", ""),
                            "eco_rationale": eco.get("rationale", ""),
                        }
                    )

        all_types = sorted(set(before_counter) | set(after_counter))
        for error_type in all_types:
            before = before_counter[error_type]
            after = after_counter[error_type]
            summary_rows.append(
                {
                    "task": task,
                    "baseline": cfg["baseline_name"],
                    "error_type": error_type,
                    "baseline_count": before,
                    "eco_count": after,
                    "delta_eco_minus_baseline": after - before,
                    "relative_reduction": (before - after) / before if before else "",
                    "n_common": len(common_ids),
                }
            )

    table_path = PROJECT_ROOT / "outputs/tables/table_error_taxonomy_before_after.csv"
    write_table(table_path, summary_rows)

    md_path = PROJECT_ROOT / args.output_md
    ensure_dir(str(md_path.parent))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# ECO-CrisisPrompt Error Cases\n\n")
        f.write(
            "Cases are selected where the baseline prediction is wrong and "
            "ECO-CrisisPrompt is correct on the same sample id.\n\n"
        )
        for task in args.tasks:
            f.write(f"## {task}\n\n")
            if task not in case_groups:
                f.write("No repaired cases found in the aligned predictions.\n\n")
                continue
            for error_type, cases in sorted(case_groups[task].items()):
                f.write(f"### {error_type}\n\n")
                f.write("| ID | Gold | Baseline | ECO | Tweet |\n")
                f.write("|---|---|---|---|---|\n")
                for case in cases:
                    f.write(
                        f"| `{case['id']}` | `{case['gold']}` | "
                        f"`{case['baseline_pred']}` | `{case['eco_pred']}` | "
                        f"{safe_text(case['text'])} |\n"
                    )
                f.write("\n")

    print(f"Error taxonomy table -> {table_path}")
    print(f"Error cases -> {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
