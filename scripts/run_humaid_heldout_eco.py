#!/usr/bin/env python
"""
HumAID leave-one-event-out evaluation for ECO-CrisisPrompt.

Default mode is intentionally conservative on runtime: it reuses a saved ECO
component prompt and selects few-shot examples only from the training side of
each held-out split. This gives a practical cross-event stress test without
re-running full prompt optimization for all 11 events.

Use --mode optimize_split for strict per-event ECO optimization. That mode is
much slower because it runs the optimizer separately for each held-out event.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CrisisSample
from src.evaluation.metrics import compute_metrics
from src.optimizers.eco_crisis_prompt import (
    ECOCrisisPromptConfig,
    ECOCrisisPromptOptimizer,
    build_component_prompt,
)
from src.prompts.parser import compute_parse_stats, parse_llm_output
from src.prompts.templates import (
    HUMANITARIAN_LABELS,
    format_few_shot_examples,
    select_few_shot_examples,
)
from src.utils.cost import LLMClient
from src.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_samples_by_id(paths: Iterable[Path]) -> Dict[str, CrisisSample]:
    samples: Dict[str, CrisisSample] = {}
    for path in paths:
        for row in read_jsonl(str(path)):
            sample = CrisisSample(**row)
            samples[sample.id] = sample
    return samples


def load_split(path: Path) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def take_ids(
    ids: List[str],
    samples_by_id: Dict[str, CrisisSample],
    max_samples: Optional[int],
    seed: int,
) -> List[CrisisSample]:
    samples = [samples_by_id[i] for i in ids if i in samples_by_id]
    if max_samples and len(samples) > max_samples:
        rng = random.Random(seed)
        samples = rng.sample(samples, max_samples)
    return samples


def load_best_examples(path: Optional[Path]) -> List[CrisisSample]:
    if not path or not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    examples = data.get("best_examples", [])
    out = []
    for row in examples:
        if isinstance(row, dict):
            try:
                out.append(CrisisSample(**row))
            except TypeError:
                continue
    return out


def evaluate_components(
    client: LLMClient,
    components: Dict[str, str],
    examples: List[CrisisSample],
    test_samples: List[CrisisSample],
    use_cache: bool,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    system = build_component_prompt(components, task="humanitarian")
    if examples:
        system += format_few_shot_examples(examples)

    y_true: List[str] = []
    y_pred: List[str] = []
    per_sample: List[Dict[str, Any]] = []

    for i, sample in enumerate(test_samples, 1):
        user = (
            f"Now classify this tweet:\n\n\"{sample.text}\""
            if examples
            else f"Classify the following tweet:\n\n\"{sample.text}\""
        )
        try:
            response, _ = client.chat(system, user, use_cache=use_cache)
            parsed = parse_llm_output(response, HUMANITARIAN_LABELS)
        except Exception as exc:
            parsed = {
                "label": "error",
                "confidence": 0.0,
                "uncertain": True,
                "rationale": f"API error: {str(exc)[:160]}",
                "parse_success": False,
                "raw_output": "",
            }

        parsed["id"] = sample.id
        parsed["text"] = sample.text[:240]
        parsed["event"] = sample.event
        parsed["gold_label"] = sample.label
        parsed["pred_label"] = parsed["label"]
        per_sample.append(parsed)
        y_true.append(sample.label)
        y_pred.append(parsed["label"])

        if i % 50 == 0:
            print(f"      evaluated {i}/{len(test_samples)}")

    metrics = compute_metrics(y_true, y_pred, labels=HUMANITARIAN_LABELS)
    metrics["parse_stats"] = compute_parse_stats(per_sample)
    return metrics, per_sample


def append_summary(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(str(path.parent))
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HumAID held-out ECO evaluation")
    parser.add_argument("--model", default="qwen3.5:27b")
    parser.add_argument("--mode", choices=["frozen_components", "optimize_split"], default="frozen_components")
    parser.add_argument("--events", nargs="*", default=None, help="Optional event names to run")
    parser.add_argument("--max-samples-per-event", type=int, default=200)
    parser.add_argument("--train-batch", type=int, default=40)
    parser.add_argument("--dev-batch", type=int, default=80)
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--beam-width", type=int, default=2)
    parser.add_argument("--num-few-shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--components",
        default="outputs/runs/eco_crisisprompt/eco_crisisprompt/humaid_standard_best_components.json",
    )
    parser.add_argument(
        "--optimization-log",
        default="outputs/runs/eco_crisisprompt/eco_crisisprompt/humaid_standard_optimization_log.json",
    )
    parser.add_argument("--output-dir", default="outputs/runs/eco_heldout")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set.")
        return 1

    sample_paths = [
        PROJECT_ROOT / "outputs/samples/humaid_train.jsonl",
        PROJECT_ROOT / "outputs/samples/humaid_dev.jsonl",
        PROJECT_ROOT / "outputs/samples/humaid_test.jsonl",
    ]
    samples_by_id = load_samples_by_id(sample_paths)

    split_dir = PROJECT_ROOT / "outputs/splits/humaid_leave_one_event"
    split_paths = sorted(split_dir.glob("holdout_*.json"))
    if args.events:
        wanted = set(args.events)
        split_paths = [p for p in split_paths if p.stem.replace("holdout_", "") in wanted]
    if not split_paths:
        print("No held-out split files matched.")
        return 1

    client = LLMClient(
        model=args.model,
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=0.0,
        cache_dir=str(PROJECT_ROOT / "outputs/cache"),
    )
    use_cache = not args.no_cache

    components_path = PROJECT_ROOT / args.components
    with open(components_path, "r", encoding="utf-8") as f:
        frozen_components = json.load(f)

    out_dir = PROJECT_ROOT / args.output_dir
    ensure_dir(str(out_dir))
    table_rows: List[Dict[str, Any]] = []

    for split_path in split_paths:
        event_name = split_path.stem.replace("holdout_", "")
        print(f"\n=== Held-out event: {event_name} ({args.mode}) ===")
        split = load_split(split_path)
        train_samples = take_ids(split.get("train", []), samples_by_id, 500, args.seed)
        dev_samples = take_ids(split.get("dev", []), samples_by_id, 200, args.seed)
        test_samples = take_ids(
            split.get("test", []),
            samples_by_id,
            args.max_samples_per_event,
            args.seed,
        )
        print(f"  train={len(train_samples)}, dev={len(dev_samples)}, test={len(test_samples)}")

        t0 = time.time()
        if args.mode == "optimize_split":
            config = ECOCrisisPromptConfig(
                max_iterations=args.max_iterations,
                beam_width=args.beam_width,
                train_batch_size=args.train_batch,
                dev_batch_size=args.dev_batch,
                num_few_shot=args.num_few_shot,
                model=args.model,
                task="humanitarian",
                seed=args.seed,
            )
            optimizer = ECOCrisisPromptOptimizer(client=client, config=config)
            result = optimizer.optimize(train_samples, dev_samples, event_name, use_cache=use_cache)
            components = result["best_components"]
            examples = result.get("best_examples", [])
            result_save = dict(result)
            result_save["best_examples"] = [
                e.to_dict() if hasattr(e, "to_dict") else e for e in result.get("best_examples", [])
            ]
            write_json(str(out_dir / f"{event_name}_optimization_log.json"), result_save)
        else:
            components = frozen_components
            examples = select_few_shot_examples(
                train_samples,
                k=args.num_few_shot,
                seed=args.seed,
            )

        metrics, predictions = evaluate_components(
            client,
            components,
            examples,
            test_samples,
            use_cache=use_cache,
        )
        elapsed = time.time() - t0

        write_jsonl(str(out_dir / f"{event_name}_predictions.jsonl"), predictions)
        write_json(str(out_dir / f"{event_name}_metrics.json"), metrics)

        row = {
            "event": event_name,
            "mode": args.mode,
            "model": args.model,
            "test_samples": len(test_samples),
            "macro_f1": metrics.get("macro_f1"),
            "accuracy": metrics.get("accuracy"),
            "critical_recall_macro": metrics.get("critical_recall_macro"),
            "critical_recall_weighted": metrics.get("critical_recall_weighted"),
            "critical_recall_worst": metrics.get("critical_recall_worst"),
            "parse_success_rate": metrics["parse_stats"].get("parse_success_rate"),
            "elapsed_s": round(elapsed, 1),
        }
        table_rows.append(row)
        print(
            f"  MF1={row['macro_f1']:.4f}, CritR={row['critical_recall_macro']:.4f}, "
            f"ParseOK={row['parse_success_rate']:.1%}"
        )

    if table_rows:
        avg = {
            "event": "AVERAGE",
            "mode": args.mode,
            "model": args.model,
            "test_samples": sum(int(r["test_samples"]) for r in table_rows),
        }
        for key in [
            "macro_f1",
            "accuracy",
            "critical_recall_macro",
            "critical_recall_weighted",
            "critical_recall_worst",
            "parse_success_rate",
        ]:
            avg[key] = sum(float(r[key]) for r in table_rows) / len(table_rows)
        avg["elapsed_s"] = sum(float(r["elapsed_s"]) for r in table_rows)
        table_rows.append(avg)

    table_path = PROJECT_ROOT / "outputs/tables/table_humaid_heldout_eco.csv"
    append_summary(table_path, table_rows)
    print(f"\nHeld-out summary -> {table_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
