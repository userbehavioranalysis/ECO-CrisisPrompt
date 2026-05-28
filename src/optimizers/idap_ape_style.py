"""
IDAP-APE-style Prompt Optimizer (Simplified Implementation)

Based on: IDAP-APE — Active Prompt Example Selection + Automatic Prompt Editing
Inspired by: Active-Prompt (Zhang et al., 2023) and APO (Pryzant et al., 2023)

Algorithm:
1. Start with a base prompt template (zero-shot)
2. Select informative few-shot examples using uncertainty-based active selection
3. Generate prompt instruction edits based on error analysis
4. Evaluate combined (examples + edited instruction) on dev set
5. Keep the best combination
6. Repeat for multiple rounds

Key differences from ProTeGi:
- Focus on example selection (which examples to show) in addition to prompt editing
- Use uncertainty-based selection: pick examples where the model is most uncertain
- Use disagreement-based selection: pick examples where model disagrees across paraphrases
"""

import copy
import json
import random
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from ..datasets.schema import CrisisSample, CRITICAL_CLASSES, is_critical_class
from ..prompts.templates import (
    build_zero_shot_prompt,
    build_few_shot_prompt,
    build_system_prompt,
    HUMANITARIAN_LABELS,
    INFORMATIVENESS_LABELS,
    JSON_OUTPUT_SPEC,
    format_few_shot_examples,
    select_few_shot_examples,
)
from ..prompts.parser import parse_llm_output, compute_parse_stats
from ..utils.cost import LLMClient, CostSummary
from ..evaluation.metrics import compute_metrics, compute_binary_metrics


# ─── Optimizer Configuration ──────────────────────────────────

@dataclass
class IDAPAPEConfig:
    """Configuration for IDAP-APE-style optimizer."""
    # Optimization
    max_iterations: int = 3
    num_examples: int = 5  # number of few-shot examples to select
    num_candidates: int = 4  # candidates per iteration
    uncertainty_batch_size: int = 100  # samples to evaluate for uncertainty
    dev_batch_size: int = 100
    
    # Logging
    log_dir: str = "outputs/runs/prompt_optimization/idap_ape"
    
    # Model
    model: str = "qwen3.5:27b"
    temperature: float = 0.0  # keep low for consistent selection
    max_tokens: int = 256
    
    # Seed
    seed: int = 42
    
    # Task
    task: str = "humanitarian"


# ─── Uncertainty-Based Example Selection ────────────────────────

def compute_example_uncertainty(
    client: LLMClient,
    system_prompt: str,
    samples: List[CrisisSample],
    task: str = "humanitarian",
    use_cache: bool = True,
) -> List[Tuple[int, float]]:
    """
    Compute uncertainty for each sample by running the model and 
    checking confidence + whether the prediction is correct.
    
    Returns list of (sample_index, uncertainty_score) sorted by uncertainty descending.
    Higher uncertainty = more informative for few-shot selection.
    """
    is_binary = (task == "informativeness")
    allowed_labels = INFORMATIVENESS_LABELS if is_binary else HUMANITARIAN_LABELS
    
    uncertainties = []
    for i, sample in enumerate(samples):
        user = f"Classify the following tweet:\n\n\"{sample.text}\""
        try:
            response, _ = client.chat(system_prompt, user, use_cache=use_cache)
        except Exception:
            uncertainties.append((i, 1.0))  # Max uncertainty on error
            continue
        
        parsed = parse_llm_output(response, allowed_labels)
        
        # Uncertainty = 1 - confidence for wrong predictions, or model's uncertain flag
        if parsed.get("uncertain", False):
            uncertainty = 1.0
        elif parsed["label"] != sample.label:
            uncertainty = 0.5 + (1.0 - parsed.get("confidence", 0.5)) * 0.5  # Wrong + low confidence
        else:
            uncertainty = 1.0 - parsed.get("confidence", 0.5)  # Correct but low confidence
        
        uncertainties.append((i, uncertainty))
    
    # Sort by uncertainty descending
    uncertainties.sort(key=lambda x: x[1], reverse=True)
    return uncertainties


def select_active_examples(
    client: LLMClient,
    system_prompt: str,
    pool_samples: List[CrisisSample],
    num_examples: int = 5,
    task: str = "humanitarian",
    use_cache: bool = True,
    seed: int = 42,
) -> List[CrisisSample]:
    """
    Select few-shot examples using IDAP-APE active selection strategy.
    
    Strategy:
    1. Compute uncertainty for all pool samples
    2. Select top-uncertain samples, but ensure label diversity
    3. If not enough uncertain samples, fill with random diverse samples
    """
    rng = random.Random(seed)
    
    # Compute uncertainties
    uncertainties = compute_example_uncertainty(
        client, system_prompt, pool_samples, task, use_cache
    )
    
    # Group by label for diversity
    by_label = defaultdict(list)
    for idx, unc in uncertainties:
        label = pool_samples[idx].label
        by_label[label].append((idx, unc))
    
    # Strategy: pick most uncertain from each label, cycling
    selected_indices = []
    labels = list(by_label.keys())
    rng.shuffle(labels)
    
    label_queues = {lbl: list(samples) for lbl, samples in by_label.items()}
    
    # First pass: pick most uncertain from each unique label
    for lbl in labels:
        if len(selected_indices) >= num_examples:
            break
        if label_queues[lbl]:
            idx, _ = label_queues[lbl].pop(0)  # Most uncertain for this label
            selected_indices.append(idx)
    
    # Second pass: fill remaining with most uncertain overall
    remaining = [(idx, unc) for idx, unc in uncertainties if idx not in selected_indices]
    for idx, _ in remaining:
        if len(selected_indices) >= num_examples:
            break
        selected_indices.append(idx)
    
    return [pool_samples[i] for i in selected_indices[:num_examples]]


# ─── Prompt Instruction Editing ────────────────────────────────

def generate_instruction_edit(
    client: LLMClient,
    errors: List[Dict[str, Any]],
    current_prompt: str,
    task: str = "humanitarian",
    use_cache: bool = True,
) -> str:
    """
    Generate an edited version of the instruction part of the prompt
    based on error analysis. This is the 'APE' part of IDAP-APE.
    """
    error_descs = []
    for i, e in enumerate(errors[:8]):
        error_descs.append(
            f"Error {i+1}: Predicted={e.get('pred_label','?')}, "
            f"Correct={e.get('gold_label','?')} — "
            f"Tweet: \"{e.get('text','')[:120]}\""
        )
    
    errors_text = "\n".join(error_descs)
    
    edit_prompt = f"""You are optimizing a crisis tweet classification prompt. Based on the errors below, suggest a CONCISE addition or modification to the instruction part of the prompt.

Error patterns:
{errors_text}

Current instruction section (first part of the prompt):
{current_prompt[:1000]}

Requirements:
1. Add at most 2-3 new rules or modify existing rules
2. Focus on the most common error patterns
3. Keep all existing label definitions and JSON format unchanged
4. Be specific about what to change and why

Output the FULL improved system prompt. Do NOT add any explanation before or after the prompt."""

    system = "You are a prompt optimization assistant that improves classification prompts based on error analysis."
    
    response, _ = client.chat(system, edit_prompt, use_cache=use_cache)
    
    # Clean markdown code blocks
    cleaned = response.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    
    # Validate candidate: must contain essential JSON output spec
    cleaned = _validate_instruction_edit(cleaned, current_prompt)
    
    return cleaned if len(cleaned) > 100 else current_prompt


def _validate_instruction_edit(candidate: str, original_prompt: str) -> str:
    """
    Validate and fix an edited prompt to ensure it contains essential components.
    """
    from ..prompts.templates import JSON_OUTPUT_SPEC, HUMANITARIAN_LABELS, INFORMATIVENESS_LABELS
    
    # Check if JSON output spec is present
    has_json_spec = '"label"' in candidate and '"confidence"' in candidate
    
    if not has_json_spec:
        candidate += "\n\n" + JSON_OUTPUT_SPEC
    
    return candidate


# ─── IDAP-APE Optimizer ────────────────────────────────────────

class IDAPAPEOptimizer:
    """
    IDAP-APE-style prompt optimizer.
    
    Key insight: Prompt optimization = informative example selection + instruction editing.
    
    Strategy per iteration:
    1. Select informative few-shot examples using uncertainty-based active selection
    2. Edit the instruction based on error analysis
    3. Evaluate the combined (examples + edited instruction) on dev set
    4. Keep the best combination
    """
    
    def __init__(
        self,
        client: LLMClient,
        config: IDAPAPEConfig = None,
    ):
        self.client = client
        self.config = config or IDAPAPEConfig()
        self.log = []
        self.best_prompt = None
        self.best_examples = None
        self.best_score = -1.0
        self.history = []
    
    def evaluate_with_examples(
        self,
        system_prompt: str,
        examples: List[CrisisSample],
        eval_samples: List[CrisisSample],
        task_name: str,
        use_cache: bool = True,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Evaluate a prompt with specific few-shot examples.
        """
        is_binary = (task_name == "cb_informativeness")
        task = "informativeness" if is_binary else "humanitarian"
        allowed_labels = INFORMATIVENESS_LABELS if is_binary else HUMANITARIAN_LABELS
        
        y_true = []
        y_pred = []
        per_sample = []
        
        for sample in eval_samples:
            # Build prompt with examples
            if examples:
                system = system_prompt
                if examples:
                    system += format_few_shot_examples(examples)
                user = f"Now classify this tweet:\n\n\"{sample.text}\""
            else:
                user = f"Classify the following tweet:\n\n\"{sample.text}\""
            
            try:
                response, _ = self.client.chat(system, user, use_cache=use_cache)
            except Exception as e:
                y_true.append(sample.label)
                y_pred.append("error")
                per_sample.append({
                    "id": sample.id, "gold_label": sample.label,
                    "pred_label": "error", "parse_success": False,
                    "rationale": f"API error: {str(e)[:100]}",
                })
                continue
            
            parsed = parse_llm_output(response, allowed_labels)
            parsed["id"] = sample.id
            parsed["text"] = sample.text[:200]
            parsed["gold_label"] = sample.label
            parsed["pred_label"] = parsed["label"]
            
            per_sample.append(parsed)
            y_true.append(sample.label)
            y_pred.append(parsed["label"])
        
        if is_binary:
            metrics = compute_binary_metrics(y_true, y_pred, positive_label="informative")
        else:
            metrics = compute_metrics(y_true, y_pred, labels=allowed_labels)
        
        return metrics, per_sample
    
    def compute_reward(self, metrics: Dict[str, Any], task_name: str) -> float:
        """Compute scalar reward from metrics."""
        is_binary = (task_name == "cb_informativeness")
        if is_binary:
            return metrics.get("f1", 0.0)
        else:
            macro_f1 = metrics.get("macro_f1", 0.0)
            crit_r = metrics.get("critical_recall_macro", 0.0)
            return 0.7 * macro_f1 + 0.3 * crit_r
    
    def optimize(
        self,
        train_samples: List[CrisisSample],
        dev_samples: List[CrisisSample],
        task_name: str,
        initial_prompt: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Run IDAP-APE optimization loop.
        """
        rng = random.Random(self.config.seed)
        is_binary = (task_name == "cb_informativeness")
        task = "informativeness" if is_binary else "humanitarian"
        
        # Initialize prompt
        if initial_prompt is None:
            initial_prompt = build_system_prompt(task)
        
        current_prompt = initial_prompt
        current_examples = select_few_shot_examples(
            train_samples, k=self.config.num_examples, seed=self.config.seed
        )
        
        # Evaluate initial
        initial_metrics, initial_results = self.evaluate_with_examples(
            current_prompt, current_examples, dev_samples, task_name, use_cache=use_cache
        )
        initial_reward = self.compute_reward(initial_metrics, task_name)
        
        self.log.append({
            "iteration": 0,
            "strategy": "initial_random_examples",
            "dev_metrics": initial_metrics,
            "reward": initial_reward,
            "examples_labels": [e.label for e in current_examples],
        })
        
        self.best_prompt = current_prompt
        self.best_examples = current_examples[:]
        self.best_score = initial_reward
        
        print(f"  [IDAP-APE] Initial: reward={initial_reward:.4f}, "
              f"examples={self.config.num_examples} (random)")
        
        for iteration in range(1, self.config.max_iterations + 1):
            print(f"\n  [IDAP-APE] Iteration {iteration}/{self.config.max_iterations}")
            
            # Sub-step A: Active example selection
            print(f"    Step A: Selecting informative examples (uncertainty-based)...")
            eval_batch = rng.sample(
                train_samples, min(self.config.uncertainty_batch_size, len(train_samples))
            )
            active_examples = select_active_examples(
                self.client, current_prompt, train_samples,
                num_examples=self.config.num_examples,
                task=task, use_cache=use_cache, seed=self.config.seed + iteration
            )
            
            # Evaluate with active examples (no instruction edit)
            dev_batch = rng.sample(
                dev_samples, min(self.config.dev_batch_size, len(dev_samples))
            )
            active_metrics, active_results = self.evaluate_with_examples(
                current_prompt, active_examples, dev_batch, task_name, use_cache=use_cache
            )
            active_reward = self.compute_reward(active_metrics, task_name)
            
            print(f"    Active examples: reward={active_reward:.4f} "
                  f"(labels: {[e.label for e in active_examples]})")
            
            # Sub-step B: Instruction editing based on errors
            print(f"    Step B: Generating instruction edit from errors...")
            errors = [r for r in active_results if r.get("pred_label") != r.get("gold_label")]
            
            if errors:
                edited_prompt = generate_instruction_edit(
                    self.client, errors, current_prompt, task=task, use_cache=use_cache
                )
                
                # Evaluate with edited prompt + active examples
                edited_metrics, edited_results = self.evaluate_with_examples(
                    edited_prompt, active_examples, dev_batch, task_name, use_cache=use_cache
                )
                edited_reward = self.compute_reward(edited_metrics, task_name)
                
                print(f"    Edited prompt + active examples: reward={edited_reward:.4f}")
            else:
                edited_prompt = current_prompt
                edited_reward = active_reward
                edited_metrics = active_metrics
            
            # Sub-step C: Random examples + edited prompt
            random_examples = select_few_shot_examples(
                train_samples, k=self.config.num_examples, seed=self.config.seed + iteration * 100
            )
            rand_edit_metrics, rand_edit_results = self.evaluate_with_examples(
                edited_prompt, random_examples, dev_batch, task_name, use_cache=use_cache
            )
            rand_edit_reward = self.compute_reward(rand_edit_metrics, task_name)
            
            print(f"    Edited prompt + random examples: reward={rand_edit_reward:.4f}")
            
            # Sub-step D: Active examples + original prompt (already computed)
            # Sub-step E: Random examples + original prompt
            rand_orig_metrics, rand_orig_results = self.evaluate_with_examples(
                current_prompt, random_examples, dev_batch, task_name, use_cache=use_cache
            )
            rand_orig_reward = self.compute_reward(rand_orig_metrics, task_name)
            
            # Keep best combination
            candidates = [
                (current_prompt, current_examples, initial_reward if iteration == 1 else self.best_score, "original"),
                (current_prompt, active_examples, active_reward, "active_examples"),
                (edited_prompt, active_examples, edited_reward, "edited+active"),
                (edited_prompt, random_examples, rand_edit_reward, "edited+random"),
                (current_prompt, random_examples, rand_orig_reward, "original+random"),
            ]
            candidates.sort(key=lambda x: x[2], reverse=True)
            best = candidates[0]
            
            current_prompt = best[0]
            current_examples = best[1]
            current_reward = best[2]
            
            if current_reward > self.best_score:
                self.best_prompt = current_prompt
                self.best_examples = current_examples[:]
                self.best_score = current_reward
                print(f"    New best: {best[3]} with reward={current_reward:.4f}")
            
            self.log.append({
                "iteration": iteration,
                "active_example_reward": active_reward,
                "edited_active_reward": edited_reward,
                "edited_random_reward": rand_edit_reward,
                "random_original_reward": rand_orig_reward,
                "best_strategy": best[3],
                "best_reward": current_reward,
                "examples_labels": [e.label for e in current_examples],
            })
        
        return {
            "best_prompt": self.best_prompt,
            "best_examples": self.best_examples,
            "best_reward": self.best_score,
            "initial_reward": initial_reward,
            "improvement": self.best_score - initial_reward,
            "num_iterations": self.config.max_iterations,
            "log": self.log,
        }