"""
Neural fine-tuning baselines for crisis tweet classification.

Models:
    - RoBERTa (roberta-base)
    - BERTweet (vinai/bertweet-base)

Uses HuggingFace Transformers Trainer API with:
    - Dev-best checkpoint saving
    - Early stopping
    - GPU memory tracking
    - Multi-seed support
"""

import os
import time
import json
import tempfile
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    EvalPrediction,
)
from sklearn.metrics import accuracy_score

from ..datasets.schema import CRITICAL_CLASSES, is_critical_class


class CrisisDataset(Dataset):
    """PyTorch Dataset for crisis tweets."""

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def compute_metrics_from_eval(p: EvalPrediction, label_list: List[str]) -> Dict[str, float]:
    """Compute metrics for HF Trainer eval. Returns macro-F1 and accuracy."""
    from sklearn.metrics import f1_score as sk_f1
    preds = np.argmax(p.predictions, axis=1)
    labels = p.label_ids
    
    acc = accuracy_score(labels, preds)
    macro_f1 = sk_f1(labels, preds, average="macro", zero_division=0)
    
    return {"accuracy": acc, "macro_f1": macro_f1}


def compute_critical_recall(y_true: np.ndarray, y_pred: np.ndarray, label_list: List[str]) -> float:
    """Compute macro critical-class recall."""
    from sklearn.metrics import recall_score as sk_recall
    rec = sk_recall(y_true, y_pred, average=None, zero_division=0)
    critical_indices = [i for i, lbl in enumerate(label_list) if is_critical_class(lbl)]
    if not critical_indices:
        return 0.0
    return float(np.mean(rec[critical_indices]))


class NeuralClassifier:
    """Wrapper for HuggingFace fine-tuning with tracking."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        label_list: List[str],
        max_seq_length: int = 128,
        batch_size: int = 16,
        eval_batch_size: int = 32,
        learning_rate: float = 2e-5,
        num_epochs: int = 10,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        early_stopping_patience: int = 3,
        fp16: bool = True,
        seed: int = 42,
        max_train_samples: Optional[int] = None,
    ):
        self.model_name = model_name
        self.num_labels = num_labels
        self.label_list = label_list
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.warmup_ratio = warmup_ratio
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.early_stopping_patience = early_stopping_patience
        self.fp16 = fp16
        self.seed = seed
        self.max_train_samples = max_train_samples

        self.tokenizer = None
        self.model = None
        self.trainer = None
        self._label_to_id = {lbl: i for i, lbl in enumerate(label_list)}
        self._id_to_label = {i: lbl for i, lbl in enumerate(label_list)}

        self.metrics: Dict[str, Any] = {}

    def _encode_labels(self, labels: List[str]) -> List[int]:
        return [self._label_to_id[l] for l in labels]

    def _decode_labels(self, ids: List[int]) -> List[str]:
        return [self._id_to_label[i] for i in ids]

    def _init_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            use_fast=True,
        )
        # BERTweet uses RoBERTa tokenizer but needs special normalization
        if "bertweet" in self.model_name.lower():
            # BERTweet normalization: lowercase + handle @ and #
            if not hasattr(self.tokenizer, "normalizeTweet"):
                # Fallback: add basic tweet normalization
                pass

    def fit(
        self,
        train_texts: List[str],
        train_labels: List[str],
        dev_texts: Optional[List[str]] = None,
        dev_labels: Optional[List[str]] = None,
    ) -> "NeuralClassifier":
        """Fine-tune the model."""
        t0 = time.time()

        # Limit training samples if specified
        if self.max_train_samples and len(train_texts) > self.max_train_samples:
            indices = np.random.RandomState(self.seed).choice(
                len(train_texts), self.max_train_samples, replace=False
            )
            train_texts = [train_texts[i] for i in indices]
            train_labels = [train_labels[i] for i in indices]

        # Initialize tokenizer and model
        self._init_tokenizer()
        
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            problem_type="single_label_classification",
            use_safetensors=True,
            ignore_mismatched_sizes=True,
        )

        # Encode labels
        train_label_ids = self._encode_labels(train_labels)
        dev_label_ids = self._encode_labels(dev_labels) if dev_labels else None

        # Create datasets
        train_dataset = CrisisDataset(train_texts, train_label_ids, self.tokenizer, self.max_seq_length)
        dev_dataset = CrisisDataset(dev_texts, dev_label_ids, self.tokenizer, self.max_seq_length) if dev_texts else None

        # Create temp output dir
        output_dir = tempfile.mkdtemp(prefix=f"neural_{self.seed}_")

        # Training args
        eval_steps = max(1, len(train_dataset) // (self.batch_size * 4))  # eval ~4x per epoch
        save_steps = eval_steps

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.eval_batch_size,
            learning_rate=self.learning_rate,
            warmup_ratio=self.warmup_ratio,
            weight_decay=self.weight_decay,
            max_grad_norm=self.max_grad_norm,
            fp16=self.fp16 and torch.cuda.is_available(),
            logging_steps=eval_steps,
            eval_strategy="steps" if dev_dataset else "no",
            eval_steps=eval_steps if dev_dataset else None,
            save_strategy="steps" if dev_dataset else "no",
            save_steps=save_steps if dev_dataset else None,
            save_total_limit=1,
            load_best_model_at_end=True if dev_dataset else False,
            metric_for_best_model="macro_f1" if dev_dataset else None,
            greater_is_better=True,
            seed=self.seed,
            dataloader_num_workers=0,  # 0 for Windows safety
            report_to="none",
            disable_tqdm=True,
            remove_unused_columns=True,
        )

        # Define compute_metrics closure
        label_list = self.label_list

        def _compute_metrics(p: EvalPrediction) -> Dict[str, float]:
            return compute_metrics_from_eval(p, label_list)

        callbacks = []
        if self.early_stopping_patience > 0 and dev_dataset:
            callbacks.append(EarlyStoppingCallback(
                early_stopping_patience=self.early_stopping_patience,
            ))

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=dev_dataset,
            compute_metrics=_compute_metrics,
            callbacks=callbacks,
        )

        # Record GPU memory before training
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated() / 1024**3

        # Train
        self.trainer.train()

        # Record training stats
        if torch.cuda.is_available():
            mem_after = torch.cuda.memory_allocated() / 1024**3
            mem_peak = torch.cuda.max_memory_allocated() / 1024**3
        else:
            mem_after = 0
            mem_peak = 0

        fit_time = time.time() - t0

        self.metrics["fit_time_s"] = round(fit_time, 2)
        self.metrics["gpu_memory_peak_gb"] = round(mem_peak, 2)
        self.metrics["gpu_memory_allocated_gb"] = round(mem_after, 2)

        # Cleanup temp dir
        import shutil
        try:
            shutil.rmtree(output_dir)
        except Exception:
            pass

        return self

    def predict(self, texts: List[str]) -> List[str]:
        """Predict labels for texts."""
        if self.trainer is None:
            raise ValueError("Model not fitted. Call fit() first.")

        dataset = CrisisDataset(texts, [0] * len(texts), self.tokenizer, self.max_seq_length)
        predictions = self.trainer.predict(dataset)
        pred_ids = np.argmax(predictions.predictions, axis=1)
        return self._decode_labels(pred_ids.tolist())

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return predicted probabilities."""
        if self.trainer is None:
            raise ValueError("Model not fitted. Call fit() first.")

        dataset = CrisisDataset(texts, [0] * len(texts), self.tokenizer, self.max_seq_length)
        predictions = self.trainer.predict(dataset)
        # Softmax
        logits = predictions.predictions
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return probs

    def cleanup(self):
        """Free GPU memory."""
        if self.model is not None:
            del self.model
        if self.tokenizer is not None:
            del self.tokenizer
        if self.trainer is not None:
            del self.trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
