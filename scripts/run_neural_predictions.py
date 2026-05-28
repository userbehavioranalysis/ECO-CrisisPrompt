#!/usr/bin/env python
"""
Train a neural classifier and export per-sample predictions with confidence.

The original neural baseline script stores aggregate metrics, but downstream
needs aligned sample-level predictions and probabilities. This script reuses the
same NeuralClassifier wrapper and writes:

  outputs/runs/neural_predictions/{task}_{model}_seed{seed}_predictions.jsonl
  outputs/runs/neural_predictions/{task}_{model}_seed{seed}_metrics.json

For downstream evaluation it can also export dev predictions with:

  outputs/runs/neural_predictions/{task}_{model}_seed{seed}_{split}_predictions.jsonl
  outputs/runs/neural_predictions/{task}_{model}_seed{seed}_{split}_metrics.json
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines.neural_finetune import NeuralClassifier
from src.datasets.schema import CrisisSample
from src.evaluation.metrics import compute_binary_metrics, compute_metrics
from src.prompts.templates import HUMANITARIAN_LABELS, INFORMATIVENESS_LABELS
from src.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl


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

TASK_CONFIGS = {
    "humaid_standard": {
        "train_path": "outputs/samples/humaid_train.jsonl",
        "dev_path": "outputs/samples/humaid_dev.jsonl",
        "test_path": "outputs/samples/humaid_test.jsonl",
        "is_binary": False,
        "positive_label": None,
        "max_train_samples": None,
    },
    "cb_humanitarian": {
        "train_path": "outputs/samples/crisisbench_humanitarian_train.jsonl",
        "dev_path": "outputs/samples/crisisbench_humanitarian_dev.jsonl",
        "test_path": "outputs/samples/crisisbench_humanitarian_test.jsonl",
        "is_binary": False,
        "positive_label": None,
        "max_train_samples": 15000,
    },
    "cb_informativeness": {
        "train_path": "outputs/samples/crisisbench_informativeness_train.jsonl",
        "dev_path": "outputs/samples/crisisbench_informativeness_dev.jsonl",
        "test_path": "outputs/samples/crisisbench_informativeness_test.jsonl",
        "is_binary": True,
        "positive_label": "informative",
        "max_train_samples": 15000,
    },
}


def load_samples(path: Path, max_samples: Optional[int] = None) -> List[CrisisSample]:
    samples: List[CrisisSample] = []
    for item in read_jsonl(str(path)):
        samples.append(CrisisSample(**item))
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples


def texts_labels(samples: List[CrisisSample]) -> Tuple[List[str], List[str]]:
    return [s.text for s in samples], [s.label for s in samples]


def evaluate_predictions(
    labels: List[str],
    preds: List[str],
    cfg: Dict[str, Any],
    metric_labels: List[str],
) -> Dict[str, Any]:
    if cfg["is_binary"]:
        return compute_binary_metrics(
            labels,
            preds,
            positive_label=cfg["positive_label"] or "informative",
        )
    return compute_metrics(labels, preds, labels=metric_labels)


def export_split_predictions(
    clf: NeuralClassifier,
    samples: List[CrisisSample],
    cfg: Dict[str, Any],
    task: str,
    model_key: str,
    model_display: str,
    seed: int,
    split: str,
    output_dir: Path,
    all_labels: List[str],
    num_train: int,
    num_dev: int,
    num_epochs: int,
) -> Dict[str, Any]:
    texts, labels = texts_labels(samples)
    preds = clf.predict(texts)
    probs = clf.predict_proba(texts)
    confs = probs.max(axis=1)
    metric_labels = INFORMATIVENESS_LABELS if cfg["is_binary"] else HUMANITARIAN_LABELS
    metrics = evaluate_predictions(labels, preds, cfg, metric_labels)

    rows: List[Dict[str, Any]] = []
    for sample, pred, conf, prob_vec in zip(samples, preds, confs, probs):
        rows.append({
            "id": sample.id,
            "text": sample.text,
            "gold_label": sample.label,
            "pred_label": pred,
            "confidence": float(conf),
            "probabilities": {
                label: float(prob_vec[i])
                for i, label in enumerate(all_labels)
            },
        })

    stem = f"{task}_{model_key}_seed{seed}"
    split_suffix = "" if split == "test" else f"_{split}"
    write_jsonl(str(output_dir / f"{stem}{split_suffix}_predictions.jsonl"), rows)
    write_json(str(output_dir / f"{stem}{split_suffix}_metrics.json"), {
        "model": model_display,
        "task": task,
        "seed": seed,
        "split": split,
        "num_train": num_train,
        "num_dev": num_dev,
        "num_eval": len(samples),
        "num_epochs": num_epochs,
        "fit_time_s": clf.metrics.get("fit_time_s", 0),
        "gpu_memory_peak_gb": clf.metrics.get("gpu_memory_peak_gb", 0),
        **metrics,
    })

    if split == "test":
        write_jsonl(str(output_dir / f"{stem}_test_predictions.jsonl"), rows)
        write_json(str(output_dir / f"{stem}_test_metrics.json"), {
            "model": model_display,
            "task": task,
            "seed": seed,
            "split": split,
            "num_train": num_train,
            "num_dev": num_dev,
            "num_eval": len(samples),
            "num_epochs": num_epochs,
            "fit_time_s": clf.metrics.get("fit_time_s", 0),
            "gpu_memory_peak_gb": clf.metrics.get("gpu_memory_peak_gb", 0),
            **metrics,
        })

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Export neural per-sample predictions")
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="roberta_base")
    parser.add_argument("--tasks", nargs="+", default=["humaid_standard", "cb_humanitarian", "cb_informativeness"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--eval-splits", nargs="+", choices=["dev", "test"], default=["test"])
    parser.add_argument("--max-dev-samples", type=int, default=500)
    parser.add_argument("--max-test-samples", type=int, default=500)
    parser.add_argument("--output-dir", type=str, default="outputs/runs/neural_predictions")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / args.output_dir
    ensure_dir(str(output_dir))

    model_cfg = MODEL_CONFIGS[args.model]

    for task in args.tasks:
        if task not in TASK_CONFIGS:
            raise ValueError(f"Unknown task: {task}")

        cfg = TASK_CONFIGS[task]
        train = load_samples(project_root / cfg["train_path"])
        dev = load_samples(project_root / cfg["dev_path"])
        eval_splits = {
            "dev": load_samples(project_root / cfg["dev_path"], max_samples=args.max_dev_samples),
            "test": load_samples(project_root / cfg["test_path"], max_samples=args.max_test_samples),
        }

        train_texts, train_labels = texts_labels(train)
        dev_texts, dev_labels = texts_labels(dev)

        eval_label_values = set()
        for split in args.eval_splits:
            eval_label_values.update(s.label for s in eval_splits[split])
        all_labels = sorted(set(train_labels) | set(dev_labels) | eval_label_values)
        eval_counts = " ".join(f"{split}={len(eval_splits[split])}" for split in args.eval_splits)
        print(f"\n[{task}] model={model_cfg['display']} train={len(train)} dev={len(dev)} {eval_counts} labels={len(all_labels)}")

        clf = NeuralClassifier(
            model_name=model_cfg["name"],
            num_labels=len(all_labels),
            label_list=all_labels,
            max_seq_length=model_cfg["max_seq_length"],
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            learning_rate=args.learning_rate,
            num_epochs=args.num_epochs,
            warmup_ratio=0.1,
            weight_decay=0.01,
            max_grad_norm=1.0,
            early_stopping_patience=args.early_stopping_patience,
            fp16=True,
            seed=args.seed,
            max_train_samples=cfg["max_train_samples"],
        )

        try:
            clf.fit(train_texts, train_labels, dev_texts, dev_labels)
            for split in args.eval_splits:
                metrics = export_split_predictions(
                    clf=clf,
                    samples=eval_splits[split],
                    cfg=cfg,
                    task=task,
                    model_key=args.model,
                    model_display=model_cfg["display"],
                    seed=args.seed,
                    split=split,
                    output_dir=output_dir,
                    all_labels=all_labels,
                    num_train=len(train),
                    num_dev=len(dev),
                    num_epochs=args.num_epochs,
                )

                if cfg["is_binary"]:
                    print(
                        f"[{task}/{split}] F1={metrics['f1']:.4f} "
                        f"P={metrics['precision']:.4f} R={metrics['recall']:.4f}"
                    )
                else:
                    print(
                        f"[{task}/{split}] MF1={metrics['macro_f1']:.4f} "
                        f"CritR={metrics['critical_recall_macro']:.4f}"
                    )

        finally:
            clf.cleanup()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
