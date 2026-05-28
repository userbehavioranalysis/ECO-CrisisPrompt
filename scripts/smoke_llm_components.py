#!/usr/bin/env python
"""
P0.4: LLM Component Smoke Test (no API calls).

Verifies that all LLM pipeline components work correctly without
requiring a real API key:

  1. Prompt templates build without errors
  2. Parser can handle:
     - Valid JSON
     - JSON in markdown code blocks
     - Invalid labels (fallback to default)
  3. Cache initialization does not error
  4. Metrics can process LLM-style label outputs

Usage:
    python scripts/smoke_llm_components.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


PASS = 0
FAIL = 0

def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  —  {detail}")


# ─── 1. Prompt Templates ───────────────────────────────────────

print("── 1. prompt templates ──")

from src.prompts.templates import (
    build_zero_shot_prompt,
    build_few_shot_prompt,
    build_event_context_prompt_full,
    select_few_shot_examples,
    HUMANITARIAN_LABELS,
    INFORMATIVENESS_LABELS,
)
from src.datasets.schema import CrisisSample

_original_sys = sys  # keep reference to real sys module


# Create dummy samples for few-shot selection
dummy_samples = []
for i, label in enumerate(HUMANITARIAN_LABELS[:5]):
    dummy_samples.append(CrisisSample(
        id=f"test_{i}",
        dataset="humaid",
        task="humanitarian",
        split="train",
        text=f"Sample tweet text about {label} situation during hurricane #{i}.",
        label=label,
        event="hurricane_test",
        event_type="hurricane",
        source="test",
        metadata={"lang": "en", "has_url": False, "has_hashtag": True},
    ))


# Test zero-shot
try:
    sp, up = build_zero_shot_prompt("People need water and shelter after the flood.", task="humanitarian")
    check("zero_shot builds", len(sp) > 0 and len(up) > 0)
    check("zero_shot has JSON spec", "json" in sp.lower() or "JSON" in sp)
    check("zero_shot has labels", "requests_or_urgent_needs" in sp)
except Exception as e:
    check("zero_shot builds", False, str(e))


# Test few-shot
try:
    examples = select_few_shot_examples(dummy_samples, k=3)
    sp, up = build_few_shot_prompt("Is anyone trapped?", examples, task="humanitarian")
    check("few_shot builds", len(sp) > 0 and len(up) > 0)
    check("few_shot has examples", "Example 1" in sp or "example" in sp.lower())
except Exception as e:
    check("few_shot builds", False, str(e))


# Test event-context
try:
    sp, up = build_event_context_prompt_full(
        "Roads are flooded.",
        task="humanitarian",
        event_name="Hurricane Maria 2017",
        event_type="hurricane",
    )
    check("event_context builds", len(sp) > 0 and len(up) > 0)
    check("event_context has event name", "Hurricane Maria" in sp or "hurricane" in sp.lower())
except Exception as e:
    check("event_context builds", False, str(e))


# Test few-shot selection
try:
    selected = select_few_shot_examples(dummy_samples, k=2, balance=True)
    check("few_shot selection balance mode", len(selected) == 2)
    labels_selected = [s.label for s in selected]
    check("few_shot selects diverse labels", len(set(labels_selected)) == 2, str(labels_selected))
except Exception as e:
    check("few_shot selection", False, str(e))


# Test informativeness prompt
try:
    sp, up = build_zero_shot_prompt("Just another day in paradise.", task="informativeness")
    check("informativeness prompt builds", len(sp) > 0 and len(up) > 0)
    check("informativeness has labels", "informative" in sp and "not_informative" in sp)
except Exception as e:
    check("informativeness prompt builds", False, str(e))


# ─── 2. JSON Parser ────────────────────────────────────────────

print("\n── 2. parser ──")

from src.prompts.parser import parse_llm_output, compute_parse_stats

allowed_humanitarian = HUMANITARIAN_LABELS
allowed_informativeness = INFORMATIVENESS_LABELS


# Test 2a: Valid JSON
try:
    raw = '{"label": "requests_or_urgent_needs", "confidence": 0.9, "uncertain": false, "rationale": "Clear request for help."}'
    result = parse_llm_output(raw, allowed_humanitarian)
    check("parse valid JSON", result["parse_success"])
    check("parse correct label", result["label"] == "requests_or_urgent_needs")
    check("parse confidence", 0.8 <= result["confidence"] <= 1.0)
    check("parse not uncertain", not result["uncertain"])
except Exception as e:
    check("parse valid JSON", False, str(e))


# Test 2b: JSON in markdown code block
try:
    raw = '```json\n{"label": "caution_and_advice", "confidence": 0.7, "uncertain": false, "rationale": "Warning tweet."}\n```'
    result = parse_llm_output(raw, allowed_humanitarian)
    check("parse code block JSON", result["parse_success"])
    check("parse code block label", result["label"] == "caution_and_advice")
except Exception as e:
    check("parse code block JSON", False, str(e))


# Test 2c: Invalid label → fallback
try:
    raw = '{"label": "completely_wrong_label", "confidence": 0.5, "uncertain": true, "rationale": "Unsure."}'
    result = parse_llm_output(raw, allowed_humanitarian)
    check("parse invalid label fallback", result["label"] == "dont_know_cant_judge")
    check("parse invalid label uncertain", result["uncertain"])
except Exception as e:
    check("parse invalid label fallback", False, str(e))


# Test 2d: Malformed JSON
try:
    raw = 'not even json at all just random text'
    result = parse_llm_output(raw, allowed_humanitarian)
    check("parse malformed", not result["parse_success"])
    check("parse malformed default label", result["label"] == "dont_know_cant_judge")
except Exception as e:
    check("parse malformed", False, str(e))


# Test 2e: Informativeness binary parsing
try:
    raw = '{"label": "informative", "confidence": 0.85, "uncertain": false, "rationale": "Contains disaster info."}'
    result = parse_llm_output(raw, allowed_informativeness)
    check("parse binary label", result["parse_success"] and result["label"] == "informative")
except Exception as e:
    check("parse binary label", False, str(e))


# Test 2f: compute_parse_stats
try:
    stats = compute_parse_stats([
        {"parse_success": True, "uncertain": False, "confidence": 0.9},
        {"parse_success": True, "uncertain": True, "confidence": 0.3},
        {"parse_success": False, "uncertain": True, "confidence": 0.0},
    ])
    check("parse stats success rate", abs(stats["parse_success_rate"] - 2/3) < 0.01)
    check("parse stats uncertain rate", abs(stats["uncertain_rate"] - 2/3) < 0.01)
except Exception as e:
    check("parse stats", False, str(e))


# ─── 3. Cache Init ─────────────────────────────────────────────

print("\n── 3. cache init ──")

from src.utils.cost import LLMClient

try:
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = os.path.join(tmpdir, "test_cache")
        client = LLMClient(
            model="gpt-4o-mini",
            api_key="sk-test-dummy",
            cache_dir=cache_dir,
            temperature=0.0,
        )
        # Check cache file was created
        cache_file = os.path.join(cache_dir, "llm_cache.db")
        check("cache init creates db", os.path.exists(cache_file))

        # Check cache insert works
        import sqlite3
        test_key = "test_hash_12345"
        client._cache_set(
            test_key, "system prompt", "user prompt",
            '{"label": "test"}', 100, 50, 200.0,
        )

        # Verify read-back
        cached = client._cache_get(test_key)
        check("cache write + read", cached is not None)
        if cached:
            check("cache response preserved", "test" in str(cached["response"]))
            check("cache token counts", cached["prompt_tokens"] == 100 and cached["completion_tokens"] == 50)
except Exception as e:
    check("cache init and ops", False, str(e))


# ─── 4. Metrics ─────────────────────────────────────────────────

print("\n── 4. metrics ──")

from src.evaluation.metrics import compute_metrics, compute_binary_metrics


# Multi-class metrics
try:
    y_true = ["requests_or_urgent_needs", "not_humanitarian", "requests_or_urgent_needs",
              "injured_or_dead_people", "caution_and_advice"]
    y_pred = ["requests_or_urgent_needs", "not_humanitarian", "not_humanitarian",
              "injured_or_dead_people", "caution_and_advice"]
    result = compute_metrics(y_true, y_pred, labels=allowed_humanitarian)
    check("metrics returns macro_f1", "macro_f1" in result)
    check("metrics returns critical_recall", "critical_recall_macro" in result)
    check("metrics macro_f1 range", 0 <= result["macro_f1"] <= 1.0)
except Exception as e:
    check("multi-class metrics", False, str(e))


# Binary metrics
try:
    y_true = ["informative", "informative", "not_informative", "informative", "not_informative"]
    y_pred = ["informative", "informative", "not_informative", "not_informative", "not_informative"]
    result = compute_binary_metrics(y_true, y_pred, positive_label="informative")
    check("binary metrics returns f1", "f1" in result)
    check("binary metrics returns fnr", "false_negative_rate" in result)
    check("binary f1 range", 0 <= result["f1"] <= 1.0)
except Exception as e:
    check("binary metrics", False, str(e))


# Metrics with unknown labels
try:
    y_true = ["informative", "not_informative"]
    y_pred = ["informative", "completely_unknown_label"]
    result = compute_binary_metrics(y_true, y_pred, positive_label="informative")
    check("metrics handles unknown labels", True)  # should not crash
except Exception as e:
    check("metrics handles unknown labels", False, str(e))


# ─── Summary ────────────────────────────────────────────────────

print(f"\n{'='*50}")
print(f"  Results: {PASS} passed, {FAIL} failed")
print(f"{'='*50}")

if FAIL == 0:
    print("\n  prompt templates: PASS")
    print("  parser: PASS")
    print("  cache init: PASS")
    print("  metrics: PASS")
    print("\n  All LLM components verified locally.")
    _original_sys.exit(0)
else:
    print(f"\n  {FAIL} test(s) FAILED. Fix before running LLM baselines.")
    _original_sys.exit(1)
