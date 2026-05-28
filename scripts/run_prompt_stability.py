#!/usr/bin/env python
"""
Prompt stability tests for ECO-CrisisPrompt.

Perturbations:
  - label_order_shuffle: shuffle label order in the schema section
  - prompt_paraphrase: paraphrase task/rule components while preserving meaning
  - few_shot_reorder: reorder the saved few-shot examples

The script reports both task metrics and prediction agreement with the original
ECO run on aligned sample ids.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.schema import CrisisSample
from src.evaluation.metrics import compute_binary_metrics, compute_metrics
from src.optimizers.eco_crisis_prompt import build_component_prompt
from src.prompts.parser import compute_parse_stats, parse_llm_output
from src.prompts.templates import (
    HUMANITARIAN_LABELS,
    HUMANITARIAN_LABEL_DESCRIPTIONS,
    INFORMATIVENESS_LABELS,
    INFORMATIVENESS_LABEL_DESCRIPTIONS,
    build_system_prompt,
    format_few_shot_examples,
)
from src.utils.cost import LLMClient
from src.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl


PROJECT_ROOT = Path(__file__).resolve().parent.parent


TASK_CONFIG = {
    "humaid_standard": {
        "sample_path": "outputs/samples/humaid_test.jsonl",
        "components": "outputs/runs/eco_crisisprompt/eco_crisisprompt/humaid_standard_best_components.json",
        "optimization_log": "outputs/runs/eco_crisisprompt/eco_crisisprompt/humaid_standard_optimization_log.json",
        "original_predictions": {
            "ECO-CrisisPrompt": "outputs/runs/eco_crisisprompt/eco_crisisprompt/humaid_standard_predictions.jsonl",
            "zero_shot": "outputs/runs/llm_baselines/humaid_standard_zero_shot_predictions.jsonl",
            "ProTeGi": "outputs/runs/prompt_optimization/protegi/humaid_standard_predictions.jsonl",
        },
        "protegi_log": "outputs/runs/prompt_optimization/protegi/humaid_standard_optimization_log.json",
        "task_type": "humanitarian",
        "is_binary": False,
    },
    "cb_humanitarian": {
        "sample_path": "outputs/samples/crisisbench_humanitarian_test.jsonl",
        "components": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_humanitarian_best_components.json",
        "optimization_log": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_humanitarian_optimization_log.json",
        "original_predictions": {
            "ECO-CrisisPrompt": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_humanitarian_predictions.jsonl",
            "zero_shot": "outputs/runs/llm_baselines/cb_humanitarian_zero_shot_predictions.jsonl",
            "ProTeGi": "outputs/runs/prompt_optimization/protegi/cb_humanitarian_predictions.jsonl",
        },
        "protegi_log": "outputs/runs/prompt_optimization/protegi/cb_humanitarian_optimization_log.json",
        "task_type": "humanitarian",
        "is_binary": False,
    },
    "cb_informativeness": {
        "sample_path": "outputs/samples/crisisbench_informativeness_test.jsonl",
        "components": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_informativeness_best_components.json",
        "optimization_log": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_informativeness_optimization_log.json",
        "original_predictions": {
            "ECO-CrisisPrompt": "outputs/runs/eco_crisisprompt/eco_crisisprompt/cb_informativeness_predictions.jsonl",
            "zero_shot": "outputs/runs/llm_baselines/cb_informativeness_zero_shot_predictions.jsonl",
            "ProTeGi": "outputs/runs/prompt_optimization/protegi/cb_informativeness_predictions.jsonl",
        },
        "protegi_log": "outputs/runs/prompt_optimization/protegi/cb_informativeness_optimization_log.json",
        "task_type": "informativeness",
        "is_binary": True,
    },
}


def load_samples(path: Path, max_samples: int) -> List[CrisisSample]:
    out = []
    for row in read_jsonl(str(path)):
        out.append(CrisisSample(**row))
        if max_samples and len(out) >= max_samples:
            break
    return out


def load_components(path: Path) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_best_prompt(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("best_prompt", "")


def load_examples(path: Path) -> List[CrisisSample]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    examples = []
    for row in data.get("best_examples", []):
        if isinstance(row, dict):
            try:
                examples.append(CrisisSample(**row))
            except TypeError:
                continue
    return examples


def load_original_predictions(path: Path) -> Dict[str, str]:
    preds = {}
    for row in read_jsonl(str(path)):
        sample_id = row.get("id")
        pred = row.get("pred_label", row.get("label"))
        if sample_id:
            preds[sample_id] = pred
    return preds


def label_schema_for(task_type: str, seed: int) -> str:
    rng = random.Random(seed)
    if task_type == "informativeness":
        labels = INFORMATIVENESS_LABELS[:]
        descriptions = INFORMATIVENESS_LABEL_DESCRIPTIONS
        heading = "\nThe labels are:"
    else:
        labels = HUMANITARIAN_LABELS[:]
        descriptions = HUMANITARIAN_LABEL_DESCRIPTIONS
        heading = "\nThe humanitarian categories are:"
    rng.shuffle(labels)
    lines = [heading]
    for label in labels:
        lines.append(f"  - {label}: {descriptions[label]}")
    return "\n".join(lines)


def replace_label_schema(system_prompt: str, task_type: str, seed: int) -> str:
    """Replace the label block in a monolithic prompt while preserving rules."""
    if task_type == "informativeness":
        marker = "The labels are:"
    else:
        marker = "The humanitarian categories are:"
    start = system_prompt.find(marker)
    end = system_prompt.find("\n\nKey principles:", start)
    if start < 0 or end < 0:
        return system_prompt + "\n" + label_schema_for(task_type, seed)
    schema = label_schema_for(task_type, seed).lstrip()
    return system_prompt[:start] + schema + system_prompt[end:]


def paraphrase_monolithic_prompt(system_prompt: str, task_type: str) -> str:
    """Add a light paraphrase layer without changing the label/output schema."""
    if task_type == "informativeness":
        guidance = (
            "Paraphrased operating guidance: judge whether the tweet carries "
            "practically useful disaster information. Count concrete updates, "
            "needs, damage, warnings, response activity, or event-specific impact "
            "as informative; treat unrelated chatter, jokes, spam, and generic "
            "comments as not_informative."
        )
    else:
        guidance = (
            "Paraphrased operating guidance: choose the humanitarian category "
            "that is directly supported by the tweet and most useful for emergency "
            "response. Give priority to urgent needs, casualties, missing people, "
            "evacuations, infrastructure damage, and rescue or donation activity; "
            "do not infer a critical label from hashtags alone."
        )
    return system_prompt + "\n\n" + guidance


def build_method_prompt(
    method: str,
    variant: str,
    cfg: Dict[str, Any],
    base_components: Dict[str, str],
    protegi_prompt: str,
    seed: int,
) -> tuple[str, List[CrisisSample], Optional[str]]:
    """Return system prompt, examples, and optional skip reason."""
    task_type = cfg["task_type"]
    if method == "ECO-CrisisPrompt":
        components = perturb_components(base_components, variant, task_type, seed)
        return build_component_prompt(components, task=task_type), load_examples(PROJECT_ROOT / cfg["optimization_log"]), None

    if method == "zero_shot":
        if variant == "few_shot_reorder":
            return "", [], "no_few_shot_examples"
        system = build_system_prompt(task_type)
    elif method == "ProTeGi":
        if variant == "few_shot_reorder":
            return "", [], "no_few_shot_examples"
        system = protegi_prompt
    else:
        raise ValueError(f"Unknown method: {method}")

    if variant == "label_order_shuffle":
        system = replace_label_schema(system, task_type, seed)
    elif variant == "prompt_paraphrase":
        system = paraphrase_monolithic_prompt(system, task_type)
    elif variant == "original":
        pass
    else:
        raise ValueError(f"Unknown variant for {method}: {variant}")
    return system, [], None


def perturb_components(
    components: Dict[str, str],
    variant: str,
    task_type: str,
    seed: int,
) -> Dict[str, str]:
    out = dict(components)
    if variant == "label_order_shuffle":
        out["label_schema"] = label_schema_for(task_type, seed)
    elif variant == "prompt_paraphrase":
        if task_type == "informativeness":
            out["task_definition"] = (
                "Act as a crisis information analyst. Decide whether the tweet "
                "contains practically useful disaster information."
            )
            out["critical_utility_rule"] = (
                "Treat direct situational updates, damage reports, needs, warnings, "
                "and response actions as informative. Treat generic opinions, jokes, "
                "spam, and unrelated chatter as not_informative."
            )
        else:
            out["task_definition"] = (
                "Act as a crisis informatics analyst. Assign each disaster tweet to "
                "the humanitarian category that best supports emergency response."
            )
            out["critical_utility_rule"] = (
                "Prioritize response-critical signals: urgent requests, casualties, "
                "missing people, evacuations, infrastructure damage, and rescue or "
                "donation activity. Do not upgrade sympathy, commentary, or hashtag-only "
                "posts into critical classes unless the tweet text supports it."
            )
        out["verification_rule"] = (
            "Before answering, check that the chosen label is directly supported by "
            "the tweet, that similar categories have not been confused, and that the "
            "most urgent supported signal is selected."
        )
        out["noise_handling_rule"] = (
            "Ignore URLs, retweet markers, emojis, and generic disaster hashtags when "
            "they do not add substantive evidence. Base the decision on the tweet text."
        )
    elif variant in ("original", "few_shot_reorder"):
        pass
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return out


def evaluate_variant(
    client: LLMClient,
    system: str,
    examples: List[CrisisSample],
    samples: List[CrisisSample],
    is_binary: bool,
    use_cache: bool,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    allowed_labels = INFORMATIVENESS_LABELS if is_binary else HUMANITARIAN_LABELS
    if examples:
        system += format_few_shot_examples(examples)

    y_true: List[str] = []
    y_pred: List[str] = []
    per_sample: List[Dict[str, Any]] = []
    for i, sample in enumerate(samples, 1):
        user = (
            f"Now classify this tweet:\n\n\"{sample.text}\""
            if examples
            else f"Classify the following tweet:\n\n\"{sample.text}\""
        )
        try:
            response, _ = client.chat(system, user, use_cache=use_cache)
            parsed = parse_llm_output(response, allowed_labels)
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
        parsed["gold_label"] = sample.label
        parsed["pred_label"] = parsed["label"]
        per_sample.append(parsed)
        y_true.append(sample.label)
        y_pred.append(parsed["label"])
        if i % 50 == 0:
            print(f"      evaluated {i}/{len(samples)}")

    if is_binary:
        metrics = compute_binary_metrics(y_true, y_pred, positive_label="informative")
    else:
        metrics = compute_metrics(y_true, y_pred, labels=HUMANITARIAN_LABELS)
    metrics["parse_stats"] = compute_parse_stats(per_sample)
    return metrics, per_sample


def write_table(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(str(path.parent))
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ECO prompt stability tests")
    parser.add_argument("--tasks", nargs="+", default=["humaid_standard", "cb_humanitarian"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["ECO-CrisisPrompt"],
        choices=["ECO-CrisisPrompt", "zero_shot", "ProTeGi"],
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["label_order_shuffle", "prompt_paraphrase", "few_shot_reorder"],
    )
    parser.add_argument("--model", default="qwen3.5:27b")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output-dir", default="outputs/runs/stability")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set.")
        return 1

    client = LLMClient(
        model=args.model,
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=0.0,
        cache_dir=str(PROJECT_ROOT / "outputs/cache"),
    )
    use_cache = not args.no_cache
    out_dir = PROJECT_ROOT / args.output_dir
    ensure_dir(str(out_dir))
    rows: List[Dict[str, Any]] = []

    for task in args.tasks:
        cfg = TASK_CONFIG[task]
        samples = load_samples(PROJECT_ROOT / cfg["sample_path"], args.max_samples)
        base_components = load_components(PROJECT_ROOT / cfg["components"])
        protegi_prompt = load_best_prompt(PROJECT_ROOT / cfg["protegi_log"])
        print(f"\n=== Stability task: {task}, samples={len(samples)} ===")

        for method in args.methods:
            original_preds = load_original_predictions(
                PROJECT_ROOT / cfg["original_predictions"][method]
            )
            for variant in args.variants:
                print(f"  Method: {method}, variant: {variant}")
                system, examples, skip_reason = build_method_prompt(
                    method,
                    variant,
                    cfg,
                    base_components,
                    protegi_prompt,
                    args.seed,
                )
                if variant == "few_shot_reorder" and examples:
                    rng = random.Random(args.seed + 1009)
                    rng.shuffle(examples)
                if skip_reason:
                    rows.append({
                        "method": method,
                        "task": task,
                        "variant": variant,
                        "model": args.model,
                        "num_samples": len(samples),
                        "skipped": True,
                        "skip_reason": skip_reason,
                    })
                    print(f"    skipped: {skip_reason}")
                    continue

                t0 = time.time()
                metrics, predictions = evaluate_variant(
                    client,
                    system,
                    examples,
                    samples,
                    cfg["is_binary"],
                    use_cache,
                )
                elapsed = time.time() - t0
                agreements = []
                for row in predictions:
                    old_pred = original_preds.get(row["id"])
                    if old_pred is not None:
                        agreements.append(old_pred == row["pred_label"])
                agreement = sum(agreements) / len(agreements) if agreements else None

                method_slug = method.lower().replace("-", "_")
                pred_path = out_dir / f"{method_slug}_{task}_{variant}_predictions.jsonl"
                metrics_path = out_dir / f"{method_slug}_{task}_{variant}_metrics.json"
                write_jsonl(str(pred_path), predictions)
                write_json(str(metrics_path), metrics)

                row = {
                    "method": method,
                    "task": task,
                    "variant": variant,
                    "model": args.model,
                    "num_samples": len(samples),
                    "prediction_agreement": agreement,
                    "parse_success_rate": metrics["parse_stats"].get("parse_success_rate"),
                    "elapsed_s": round(elapsed, 1),
                    "skipped": False,
                }
                if cfg["is_binary"]:
                    row["f1"] = metrics.get("f1")
                    row["precision"] = metrics.get("precision")
                    row["recall"] = metrics.get("recall")
                else:
                    row["macro_f1"] = metrics.get("macro_f1")
                    row["accuracy"] = metrics.get("accuracy")
                    row["critical_recall_macro"] = metrics.get("critical_recall_macro")
                rows.append(row)
                metric_value = row.get("macro_f1", row.get("f1"))
                print(f"    score={metric_value:.4f}, agreement={agreement:.1%}")

    table_path = PROJECT_ROOT / "outputs/tables/table_prompt_stability.csv"
    write_table(table_path, rows)
    print(f"\nStability table -> {table_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
