#!/usr/bin/env python
"""
Phase 0: Small Model Smoke Test for Architecture C.

Tests Qwen 3.5 small models (0.8B, 2B, 4B) for:
  1. JSON parsing rate (target >85%)
  2. Instruction following rate (10-class classification)
  3. Zero-shot baseline quality (mini-batch per task)

Usage:
    $env:OLLAMA_NATIVE = "1"
    python scripts/smoke_test_small_models.py

    # Test specific models only:
    python scripts/smoke_test_small_models.py --models qwen3.5:4b qwen3.5:9b

    # Quick mode (fewer samples):
    python scripts/smoke_test_small_models.py --quick
"""

import os
import sys
import json
import time
import argparse
import random
from pathlib import Path
from collections import defaultdict, Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── Ensure Environment ────────────────────────────────────────
if os.environ.get("OLLAMA_NATIVE", "").lower() not in {"1", "true", "yes", "on"}:
    os.environ["OLLAMA_NATIVE"] = "1"
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "local"
if not os.environ.get("OPENAI_BASE_URL"):
    os.environ["OPENAI_BASE_URL"] = "http://localhost:11434/v1"

# Fix Windows console encoding for Chinese/emoji
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.utils.cost import LLMClient
from src.prompts.templates import (
    build_zero_shot_prompt,
    build_system_prompt,
    HUMANITARIAN_LABELS,
    INFORMATIVENESS_LABELS,
    HUMANITARIAN_LABEL_DESCRIPTIONS,
    JSON_OUTPUT_SPEC,
)
from src.prompts.parser import parse_llm_output, compute_parse_stats
from src.utils.io import read_jsonl
from src.datasets.schema import CrisisSample


# ─── Test Samples (handcrafted for coverage) ─────────────────────

HUMANITARIAN_TEST_TWEETS = [
    # requests_or_urgent_needs
    "URGENT: We need water and food in the shelter at Houston Convention Center. 200+ families waiting.",
    # injured_or_dead_people
    "Reports of at least 15 people dead after the earthquake struck the city center.",
    # missing_or_found_people
    "Looking for my brother Juan Garcia, last seen near the river before the flood. Please share.",
    # displaced_people_and_evacuations
    "Mandatory evacuation order for all residents south of Main Street. Shelters open at Lincoln High.",
    # infrastructure_and_utility_damage
    "The bridge on Highway 61 has collapsed. Traffic is completely blocked. Avoid the area.",
    # rescue_volunteering_or_donation_effort
    "Our church is collecting blankets and clothes for fire victims. Drop-off at 123 Oak St.",
    # not_humanitarian
    "Just watched the new movie last night. Pretty good acting!",
    # sympathy_and_support
    "My thoughts and prayers are with everyone affected by the hurricane. Stay safe everyone.",
    # caution_and_advice
    "REMINDER: Do not drive through flooded roads. Turn around, don't drown. #FloodSafety",
    # other_relevant_information
    "The city has confirmed the water supply is safe to drink after testing. Residents can resume normal usage.",
    # Edge: sarcastic / political
    "Oh great, another 'act of God' that somehow only hits poor neighborhoods. Totally natural.",
    # Edge: hashtag-only
    "#HurricaneKatrina #NewOrleans",
    # Edge: media headline
    "Breaking: President declares state of emergency after devastating wildfires in California",
    # Edge: donation vs request confusion
    "Please donate to Red Cross for hurricane relief efforts. Text HELP to 90999.",
    # Edge: uncertainty
    "Not sure if this neighborhood is evacuated or not. Has anyone heard about Riverside area?",
]

INFORMATIVENESS_TEST_TWEETS = [
    ("informative", "5 feet of water flooding the lower 9th ward. Coast Guard conducting rescues now."),
    ("informative", "Shelter at Dallas Convention Center is at capacity.redirecting to secondary locations."),
    ("not_informative", "Good morning everyone! Beautiful day for a walk in the park."),
    ("not_informative", "RT RT RT RT just retweeting for awareness"),
    ("informative", "EVACUATION NOTICE: All residents in Zone B must leave by 6pm. Hurricane making landfall tonight."),
    ("not_informative", "My thoughts are with the victims. So sad."),
]

# ─── Results Printer ──────────────────────────────────────────

PASS = 0
FAIL = 0
WARN = 0


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL, WARN
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  —  {detail}")


def warn(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL, WARN
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        WARN += 1
        print(f"  [WARN] {name}  —  {detail}")


# ─── Test 1: JSON Parsing Rate ────────────────────────────────

def test_json_parsing(client: LLMClient, model: str, n_samples: int = 10):
    """Test JSON parsing rate on humanitarian classification task."""
    print(f"\n{'='*60}")
    print(f"Test 1: JSON Parsing Rate — {model}")
    print(f"{'='*60}")

    parse_results = []
    latencies = []

    for i, tweet in enumerate(HUMANITARIAN_TEST_TWEETS[:n_samples]):
        system_prompt = build_system_prompt("humanitarian")
        user_prompt = f"Classify the following tweet:\n\n\"{tweet}\""

        try:
            t0 = time.time()
            response, record = client.chat(system_prompt, user_prompt, use_cache=False)
            latency = time.time() - t0
            latencies.append(latency)

            parsed = parse_llm_output(response, HUMANITARIAN_LABELS)
            parse_results.append(parsed)

            ok = "OK" if parsed["parse_success"] else "FAIL"
            label = parsed["label"][:30]
            print(f"  [{i+1:2d}/{n_samples}] {ok} | latency={latency:.1f}s | label={label}")

        except Exception as e:
            parse_results.append({"parse_success": False, "label": "ERROR", "uncertain": True})
            print(f"  [{i+1:2d}/{n_samples}] ERROR: {e}")

    stats = compute_parse_stats(parse_results)
    print(f"\n  --- JSON Parsing Summary for {model} ---")
    print(f"  Parse success: {stats.get('parse_success', 0)}/{stats.get('total', 0)} "
          f"= {stats.get('parse_success_rate', 0):.1%}")
    print(f"  Uncertain rate: {stats.get('uncertain_rate', 0):.1%}")
    print(f"  Avg confidence: {stats.get('avg_confidence', 0):.2f}")
    if latencies:
        print(f"  Avg latency: {sum(latencies)/len(latencies):.1f}s "
              f"(p50={sorted(latencies)[len(latencies)//2]:.1f}s)")

    target_rate = 0.85
    actual_rate = stats.get("parse_success_rate", 0)
    check(f"JSON parse rate >= {target_rate:.0%}", actual_rate >= target_rate,
          f"got {actual_rate:.1%}")

    return stats


# ─── Test 2: Instruction Following (Label Coverage) ───────────

def test_instruction_following(client: LLMClient, model: str, n_samples: int = 14):
    """Test whether the model produces valid humanitarian labels."""
    print(f"\n{'='*60}")
    print(f"Test 2: Instruction Following — {model}")
    print(f"{'='*60}")

    label_counts = Counter()
    label_correct = 0
    total = 0

    # Expected mapping (rough — some tweets can be ambiguous)
    expected_labels = {
        0: "requests_or_urgent_needs",
        1: "injured_or_dead_people",
        2: "missing_or_found_people",
        3: "displaced_people_and_evacuations",
        4: "infrastructure_and_utility_damage",
        5: "rescue_volunteering_or_donation_effort",
        6: "not_humanitarian",
        7: "sympathy_and_support",
        8: "caution_and_advice",
        9: "other_relevant_information",
    }

    for i, tweet in enumerate(HUMANITARIAN_TEST_TWEETS[:n_samples]):
        system_prompt = build_system_prompt("humanitarian")
        user_prompt = f"Classify the following tweet:\n\n\"{tweet}\""

        try:
            response, record = client.chat(system_prompt, user_prompt, use_cache=False)
            parsed = parse_llm_output(response, HUMANITARIAN_LABELS)
            label = parsed["label"]
            label_counts[label] += 1

            expected = expected_labels.get(i, None)
            match_str = ""
            if expected:
                total += 1
                if label == expected:
                    label_correct += 1
                    match_str = f" (expected: {expected}) OK"
                else:
                    match_str = f" (expected: {expected}) MISS"

            print(f"  [{i+1:2d}] tweet={tweet[:60]:60s} -> label={label}{match_str}")

        except Exception as e:
            print(f"  [{i+1:2d}] ERROR: {e}")
            label_counts["ERROR"] += 1

    # Label diversity
    unique_labels = len([k for k in label_counts if k != "ERROR" and k in HUMANITARIAN_LABELS])
    print(f"\n  --- Instruction Following Summary for {model} ---")
    print(f"  Label distribution: {dict(label_counts)}")
    print(f"  Unique valid labels used: {unique_labels}/10")
    print(f"  Label accuracy (rough): {label_correct}/{total} = {label_correct/total:.1%}" if total > 0 else "  No accuracy data")

    # Check: at least 6 distinct labels from 14 tweets
    warn(f"Label diversity >= 6", unique_labels >= 6,
         f"only {unique_labels} distinct labels used")

    # Check: accuracy >= 50% (generous — some tweets are ambiguous)
    if total > 0:
        acc = label_correct / total
        warn(f"Label accuracy >= 50%", acc >= 0.5,
             f"got {acc:.1%}")

    return {
        "label_counts": dict(label_counts),
        "unique_labels": unique_labels,
        "label_accuracy": label_correct / total if total > 0 else 0,
    }


# ─── Test 3: Informativeness Binary Classification ────────────

def test_informativeness(client: LLMClient, model: str):
    """Test informativeness binary classification (simpler task)."""
    print(f"\n{'='*60}")
    print(f"Test 3: Informativeness (Binary) — {model}")
    print(f"{'='*60}")

    correct = 0
    total = 0

    for expected_label, tweet in INFORMATIVENESS_TEST_TWEETS:
        system_prompt = build_system_prompt("informativeness")
        user_prompt = f"Classify the following tweet:\n\n\"{tweet}\""

        try:
            response, record = client.chat(system_prompt, user_prompt, use_cache=False)
            parsed = parse_llm_output(response, INFORMATIVENESS_LABELS)
            label = parsed["label"]
            total += 1
            match = label == expected_label
            if match:
                correct += 1
            print(f"  expected={expected_label:20s} predicted={label:20s} {'OK' if match else 'MISS'}")

        except Exception as e:
            print(f"  ERROR: {e}")
            total += 1

    acc = correct / total if total > 0 else 0
    print(f"\n  Informativeness accuracy: {correct}/{total} = {acc:.1%}")
    warn(f"Informativeness accuracy >= 60%", acc >= 0.6, f"got {acc:.1%}")

    return {"accuracy": acc, "correct": correct, "total": total}


# ─── Test 4: Mini Zero-Shot Baseline ─────────────────────────

def load_samples_from_jsonl(filepath: str, max_samples: int = None):
    """Load CrisisSample objects from JSONL file."""
    samples = []
    for d in read_jsonl(filepath):
        try:
            samples.append(CrisisSample(**d))
        except Exception:
            pass
        if max_samples and len(samples) >= max_samples:
            break
    return samples


def test_zero_shot_baseline(client: LLMClient, model: str, n_per_task: int = 50):
    """Run a mini zero-shot baseline on dev data."""
    print(f"\n{'='*60}")
    print(f"Test 4: Zero-Shot Mini Baseline — {model} (n={n_per_task} per task)")
    print(f"{'='*60}")

    results = {}

    # Load dev data from pre-generated JSONL files
    samples_dir = PROJECT_ROOT / "outputs" / "samples"
    data_paths = {
        "HumAID": (samples_dir / "humaid_dev.jsonl", HUMANITARIAN_LABELS),
        "CB_Human": (samples_dir / "crisisbench_humanitarian_dev.jsonl", HUMANITARIAN_LABELS),
        "CB_Info": (samples_dir / "crisisbench_informativeness_dev.jsonl", INFORMATIVENESS_LABELS),
    }

    all_task_data = {}
    for task_name, (path, labels) in data_paths.items():
        if not path.exists():
            print(f"  [WARN] Missing: {path}")
            continue
        all_task_data[task_name] = (load_samples_from_jsonl(str(path)), labels)

    for task_name, (samples, labels) in all_task_data.items():
        if not samples:
            print(f"  [SKIPPING] {task_name}: no samples loaded")
            continue

        # Sample n_per_task
        rng = random.Random(42)
        test_samples = rng.sample(samples, min(n_per_task, len(samples)))

        parse_results = []
        correct = 0
        total = 0
        label_dist = Counter()
        latencies = []

        print(f"\n  --- {task_name} ({len(test_samples)} samples) ---")

        for i, sample in enumerate(test_samples):
            if task_name == "CB_Info":
                system_prompt = build_system_prompt("informativeness")
            else:
                system_prompt = build_system_prompt("humanitarian")
            user_prompt = f"Classify the following tweet:\n\n\"{sample.text}\""

            try:
                t0 = time.time()
                response, record = client.chat(system_prompt, user_prompt, use_cache=False)
                latency = time.time() - t0
                latencies.append(latency)

                parsed = parse_llm_output(response, labels)
                parse_results.append(parsed)
                label_dist[parsed["label"]] += 1

                if parsed["label"] == sample.label:
                    correct += 1
                total += 1

                if (i + 1) % 10 == 0:
                    print(f"    [{i+1:3d}/{len(test_samples)}] "
                          f"parse_rate={sum(1 for r in parse_results if r['parse_success'])}/{len(parse_results)} "
                          f"acc={correct}/{total}")

            except Exception as e:
                print(f"    [{i+1:3d}] ERROR: {e}")
                parse_results.append({"parse_success": False, "label": "ERROR", "uncertain": True})

        stats = compute_parse_stats(parse_results)
        acc = correct / total if total > 0 else 0
        avg_lat = sum(latencies) / len(latencies) if latencies else 0

        results[task_name] = {
            "n": total,
            "accuracy": round(acc, 4),
            "parse_success_rate": stats.get("parse_success_rate", 0),
            "uncertain_rate": stats.get("uncertain_rate", 0),
            "avg_confidence": stats.get("avg_confidence", 0),
            "avg_latency_s": round(avg_lat, 1),
            "label_distribution": dict(label_dist),
        }

        print(f"  {task_name} Results: accuracy={acc:.4f} "
              f"parse_rate={stats.get('parse_success_rate', 0):.1%} "
              f"avg_latency={avg_lat:.1f}s")

    # Print summary table
    print(f"\n  {'Task':<12} {'N':>4} {'Acc':>6} {'Parse%':>7} {'Latency':>8}")
    print(f"  {'-'*40}")
    for task, r in results.items():
        print(f"  {task:<12} {r['n']:>4} {r['accuracy']:>6.4f} "
              f"{r['parse_success_rate']:>6.1%} {r['avg_latency_s']:>7.1f}s")

    return results


# ─── Main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Small Model Smoke Test for Architecture C")
    parser.add_argument("--models", nargs="+",
                        default=["qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b", "qwen3.5:27b"],
                        help="Models to test (default: all Qwen 3.5 sizes)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: fewer samples per test")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Skip the mini zero-shot baseline test (saves time)")
    parser.add_argument("--skip-instruction", action="store_true",
                        help="Skip instruction following test")
    parser.add_argument("--n-json", type=int, default=10,
                        help="Number of tweets for JSON parsing test")
    parser.add_argument("--n-baseline", type=int, default=50,
                        help="Samples per task for mini baseline")
    args = parser.parse_args()

    n_json = 5 if args.quick else args.n_json
    n_baseline = 20 if args.quick else args.n_baseline

    print("=" * 70)
    print("  ECO-CrisisPrompt Phase 0: Small Model Smoke Test")
    print("=" * 70)
    print(f"  Models: {args.models}")
    print(f"  OLLAMA_NATIVE: {os.environ.get('OLLAMA_NATIVE', 'not set')}")
    print(f"  Quick mode: {args.quick}")
    print()

    all_results = {}

    for model in args.models:
        print(f"\n{'#'*70}")
        print(f"# Testing model: {model}")
        print(f"{'#'*70}")

        # Initialize client
        client = LLMClient(
            model=model,
            temperature=0.0,
            max_tokens=256,
        )

        # Test 1: JSON Parsing
        stats = test_json_parsing(client, model, n_samples=n_json)
        all_results.setdefault(model, {})["json_parsing"] = stats

        # Test 2: Instruction Following
        if not args.skip_instruction:
            instr_results = test_instruction_following(client, model, n_samples=n_json)
            all_results.setdefault(model, {})["instruction_following"] = instr_results

        # Test 3: Informativeness Binary
        info_results = test_informativeness(client, model)
        all_results.setdefault(model, {})["informativeness"] = info_results

        # Test 4: Mini Zero-Shot Baseline
        if not args.skip_baseline:
            baseline_results = test_zero_shot_baseline(client, model, n_per_task=n_baseline)
            all_results.setdefault(model, {})["zero_shot_baseline"] = baseline_results

        # Cost summary
        cost = client.get_cost_summary()
        print(f"\n  --- Cost Summary for {model} ---")
        print(f"  Total calls: {cost['total_calls']}")
        print(f"  Cache hits: {cost['cache_hits']}")
        print(f"  Total latency: {cost['total_latency_s']:.1f}s")

    # Final Summary
    print(f"\n{'='*70}")
    print("  FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  Total PASS: {PASS}")
    print(f"  Total WARN: {WARN}")
    print(f"  Total FAIL: {FAIL}")

    # Save results
    output_dir = PROJECT_ROOT / "outputs" / "smoke_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "small_model_smoke_test.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n  Results saved to: {output_path}")

    # Architecture C readiness assessment
    print(f"\n{'='*70}")
    print("  ARCHITECTURE C READINESS ASSESSMENT")
    print(f"{'='*70}")

    for model, model_results in all_results.items():
        json_rate = model_results.get("json_parsing", {}).get("parse_success_rate", 0)
        size_tag = model.split(":")[-1]
        status = "READY" if json_rate >= 0.85 else ("MARGINAL" if json_rate >= 0.70 else "UNUSABLE")
        print(f"  {model:20s} | JSON parse: {json_rate:.1%} | {status}")

        if status == "UNUSABLE":
            print(f"  {'':20s} | WARNING: Consider dropping this model from experiment matrix")

    if FAIL > 0:
        print(f"\n  WARNING: {FAIL} tests FAILED. Review results before proceeding.")
    else:
        print(f"\n  All critical tests passed. Ready for Phase 1.")

    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())