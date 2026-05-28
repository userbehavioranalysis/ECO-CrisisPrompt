"""
ECO-CrisisPrompt: Utility-, Uncertainty-, and Cost-Aware Prompt Optimization
for Cross-Event Social Media Disaster Intelligence

Main optimizer module implementing:
1. Crisis error taxonomy → component mapping
2. Component-localized prompt update
3. Multi-objective reward (macro-F1 + critical recall + cross-event + uncertainty - cost - invalid rate)
4. Beam/evolutionary candidate search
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
    build_system_prompt,
    build_few_shot_prompt,
    build_event_context_prompt_full,
    HUMANITARIAN_LABELS,
    INFORMATIVENESS_LABELS,
    HUMANITARIAN_LABEL_DESCRIPTIONS,
    INFORMATIVENESS_LABEL_DESCRIPTIONS,
    JSON_OUTPUT_SPEC,
    format_few_shot_examples,
    select_few_shot_examples,
)
from ..prompts.parser import parse_llm_output, compute_parse_stats
from ..utils.cost import LLMClient, CostSummary
from ..evaluation.metrics import compute_metrics, compute_binary_metrics


# ─── Crisis Error Taxonomy ─────────────────────────────────────

CRISIS_ERROR_TYPES = [
    "non_humanitarian_false_alarm",
    "missed_urgent_need",
    "missed_casualty_or_missing",
    "damage_vs_general_info_confusion",
    "evacuation_vs_advice_confusion",
    "donation_vs_request_confusion",
    "hashtag_event_leakage",
    "sarcasm_political_noise",
    "uncertain_claim_overconfidence",
    "format_failure",
]

# Error → Component mapping (from experiment plan §7)
ERROR_TO_COMPONENT = {
    "missed_urgent_need": ["critical_utility_rule", "label_schema"],
    "missed_casualty_or_missing": ["critical_utility_rule", "label_schema"],
    "damage_vs_general_info_confusion": ["label_schema", "verification_rule"],
    "evacuation_vs_advice_confusion": ["label_schema", "event_context_rule"],
    "donation_vs_request_confusion": ["label_schema"],
    "hashtag_event_leakage": ["event_context_rule", "verification_rule"],
    "sarcasm_political_noise": ["uncertainty_abstention_rule", "noise_handling_rule"],
    "uncertain_claim_overconfidence": ["uncertainty_abstention_rule", "verification_rule"],
    "non_humanitarian_false_alarm": ["task_definition", "verification_rule"],
    "format_failure": ["structured_output_rule"],
}

# Prompt component definitions (from experiment plan §7)
PROMPT_COMPONENTS = [
    "task_definition",
    "label_schema",
    "critical_utility_rule",
    "event_context_rule",
    "uncertainty_abstention_rule",
    "noise_handling_rule",
    "structured_output_rule",
    "verification_rule",
]

# Default component contents (modular system prompt sections)
DEFAULT_COMPONENTS = {
    "task_definition": (
        "You are a crisis informatics expert. Your task is to classify disaster-related tweets "
        "into categories that help emergency responders understand the humanitarian impact."
    ),
    "label_schema": None,  # Will be dynamically generated based on task
    "critical_utility_rule": (
        "Key principles:\n"
        "1. Focus on actionable humanitarian information, not general sentiment.\n"
        "2. 'requests_or_urgent_needs' is the highest priority — always flag any indication "
        "of people needing help, food, water, shelter, rescue, or medical aid.\n"
        "3. 'injured_or_dead_people' and 'missing_or_found_people' are critical — report any "
        "mention of casualties.\n"
        "4. If the tweet is sarcastic, political commentary, or contains only hashtags/URLs "
        "without clear humanitarian content, classify as 'not_humanitarian'.\n"
        "5. If you are genuinely unsure or the evidence is insufficient, set 'uncertain': true "
        "and use 'dont_know_cant_judge'."
    ),
    "event_context_rule": "",
    "uncertainty_abstention_rule": (
        "If you are genuinely unsure about the classification, set 'uncertain': true. "
        "Common uncertain cases include: sarcastic tweets, political commentary, tweets with "
        "only hashtags and no clear content, or tweets where the humanitarian relevance is ambiguous."
    ),
    "noise_handling_rule": (
        "Handle noise carefully:\n"
        "- Ignore URLs, RT prefixes, and emoji when determining the classification.\n"
        "- Focus on the substantive content of the tweet.\n"
        "- Hashtags like #prayfor may indicate sympathy, not urgent need."
    ),
    "structured_output_rule": JSON_OUTPUT_SPEC,
    "verification_rule": (
        "Before finalizing your classification, verify:\n"
        "1. The predicted label is supported by the tweet content.\n"
        "2. You have not confused similar categories (e.g., 'donation' vs 'request').\n"
        "3. If the tweet contains multiple signals, prioritize the most urgent one."
    ),
}


# ─── Error Classification ────────────────────────────────────────

def classify_error(gold_label: str, pred_label: str, text: str, is_uncertain: bool = False,
                  parse_success: bool = True) -> str:
    """
    Classify a prediction error into crisis error taxonomy.
    
    Returns one of CRISIS_ERROR_TYPES.
    """
    if not parse_success:
        return "format_failure"
    
    if is_uncertain:
        return "uncertain_claim_overconfidence"
    
    if pred_label == gold_label:
        return ""  # Not an error
    
    # Check hashtag/event leakage
    if gold_label in ("not_humanitarian", "sympathy_and_support") and pred_label in CRITICAL_CLASSES:
        return "non_humanitarian_false_alarm"
    
    # Check missed urgent needs
    if gold_label == "requests_or_urgent_needs" and pred_label != gold_label:
        return "missed_urgent_need"
    
    # Check missed casualties
    if gold_label == "injured_or_dead_people" and pred_label != gold_label:
        return "missed_casualty_or_missing"
    
    if gold_label == "missing_or_found_people" and pred_label != gold_label:
        return "missed_casualty_or_missing"
    
    # Check damage vs general info confusion
    if (gold_label == "infrastructure_and_utility_damage" and pred_label in ("other_relevant_information", "not_humanitarian")) or \
       (gold_label in ("other_relevant_information", "not_humanitarian") and pred_label == "infrastructure_and_utility_damage"):
        return "damage_vs_general_info_confusion"
    
    # Check evacuation vs advice confusion
    if (gold_label == "displaced_people_and_evacuations" and pred_label == "caution_and_advice") or \
       (gold_label == "caution_and_advice" and pred_label == "displaced_people_and_evacuations"):
        return "evacuation_vs_advice_confusion"
    
    # Check donation vs request confusion
    if (gold_label == "rescue_volunteering_or_donation_effort" and pred_label == "requests_or_urgent_needs") or \
       (gold_label == "requests_or_urgent_needs" and pred_label == "rescue_volunteering_or_donation_effort"):
        return "donation_vs_request_confusion"
    
    # Check hashtag leakage
    if "#" in text and len(text) < 50:
        return "hashtag_event_leakage"
    
    # Fallback: non-humanitarian false alarm for certain confusions
    if pred_label == "not_humanitarian" and gold_label not in ("not_humanitarian", "sympathy_and_support", "dont_know_cant_judge"):
        return "non_humanitarian_false_alarm"
    
    return "non_humanitarian_false_alarm"  # Default error type


def get_affected_components(error_type: str) -> List[str]:
    """Get prompt components affected by a given error type."""
    return ERROR_TO_COMPONENT.get(error_type, ["task_definition"])


# ─── Component-Based Prompt Builder ─────────────────────────────

def build_component_prompt(
    components: Dict[str, str],
    task: str = "humanitarian",
    event_name: Optional[str] = None,
    event_type: Optional[str] = None,
) -> str:
    """
    Build a full system prompt from modular components.
    
    This is the key innovation of ECO-CrisisPrompt — the prompt is
    composed of independently modifiable components.
    """
    if task == "humanitarian":
        labels_str = "\n".join(
            f"  - {lbl}: {HUMANITARIAN_LABEL_DESCRIPTIONS[lbl]}"
            for lbl in HUMANITARIAN_LABELS
        )
        task_desc = components.get("task_definition", DEFAULT_COMPONENTS["task_definition"])
        label_schema = f"\nThe humanitarian categories are:\n{labels_str}\n"
    else:
        labels_str = "\n".join(
            f"  - {lbl}: {INFORMATIVENESS_LABEL_DESCRIPTIONS[lbl]}"
            for lbl in INFORMATIVENESS_LABELS
        )
        task_desc = components.get("task_definition", 
            "You are a crisis informatics expert. Your task is to determine whether a tweet "
            "contains informative content related to a disaster event.")
        label_schema = f"\nThe labels are:\n{labels_str}\n"
    
    # Build prompt from components
    parts = [task_desc]
    
    if label_schema:
        parts.append(label_schema)
    
    # Label schema component (if overridden)
    custom_label_schema = components.get("label_schema")
    if custom_label_schema:
        parts[-1] = custom_label_schema  # Replace default
    
    # Critical utility rule
    critical_rule = components.get("critical_utility_rule", DEFAULT_COMPONENTS["critical_utility_rule"])
    if critical_rule:
        parts.append(critical_rule)
    
    # Event context
    event_rule = components.get("event_context_rule", DEFAULT_COMPONENTS["event_context_rule"])
    if event_rule:
        parts.append(event_rule)
    elif event_name or event_type:
        context_parts = ["\nEvent context for the tweet you are about to classify:"]
        if event_name:
            context_parts.append(f"- Disaster event: {event_name}")
        if event_type:
            context_parts.append(f"- Disaster type: {event_type}")
        context_parts.append("- Use this context ONLY to better understand the tweet content. Do NOT use the event name alone to guess the label.")
        parts.append(" ".join(context_parts))
    
    # Uncertainty abstention rule
    uncertainty_rule = components.get("uncertainty_abstention_rule", DEFAULT_COMPONENTS["uncertainty_abstention_rule"])
    if uncertainty_rule:
        parts.append(uncertainty_rule)
    
    # Noise handling rule
    noise_rule = components.get("noise_handling_rule", DEFAULT_COMPONENTS["noise_handling_rule"])
    if noise_rule:
        parts.append(noise_rule)
    
    # Structured output rule (always include)
    output_rule = components.get("structured_output_rule", DEFAULT_COMPONENTS["structured_output_rule"])
    if output_rule:
        parts.append(output_rule)
    
    # Verification rule
    verification_rule = components.get("verification_rule", DEFAULT_COMPONENTS["verification_rule"])
    if verification_rule:
        parts.append(verification_rule)
    
    return "\n\n".join(parts)


# ─── Component Update Generator ────────────────────────────────

def generate_component_update(
    client: LLMClient,
    component_name: str,
    current_content: str,
    error_types: List[str],
    error_examples: List[Dict[str, Any]],
    task: str = "humanitarian",
    use_cache: bool = True,
) -> str:
    """
    Generate an updated version of a specific prompt component
    based on observed error types.
    """
    error_desc = []
    for i, e in enumerate(error_examples[:5]):
        error_desc.append(
            f"Example {i+1}: Predicted={e.get('pred_label','?')}, "
            f"Correct={e.get('gold_label','?')} — "
            f"Tweet: \"{e.get('text','')[:120]}\""
        )
    
    errors_text = "\n".join(error_desc)
    error_types_str = ", ".join(error_types)
    
    component_descriptions = {
        "task_definition": "the main task description and role definition",
        "label_schema": "the label definitions and category descriptions",
        "critical_utility_rule": "rules about prioritizing critical categories like urgent needs, casualties, and missing persons",
        "event_context_rule": "rules about using disaster event context (event name, type) to help classification",
        "uncertainty_abstention_rule": "rules about when to output 'uncertain' instead of a confident label",
        "noise_handling_rule": "rules about handling URLs, hashtags, RTs, emoji, and other noise in tweets",
        "structured_output_rule": "the JSON output format specification",
        "verification_rule": "rules for self-checking predictions before finalizing",
    }
    
    component_desc = component_descriptions.get(component_name, component_name)
    
    update_prompt = f"""You are improving a crisis tweet classification prompt. The component "{component_name}" ({component_desc}) is causing errors.

Error types affecting this component: {error_types_str}

Misclassified examples:
{errors_text}

Current content of this component:
---
{current_content}
---

Produce an improved version of ONLY this component that addresses the identified errors.
Keep the same style and scope. Only change what is necessary.

Output ONLY the improved component text, nothing else."""

    system = "You are a crisis informatics and prompt engineering expert."
    response, _ = client.chat(system, update_prompt, use_cache=use_cache)
    
    # Clean response
    cleaned = response.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    
    # Validate: must contain essential elements based on component type
    if component_name == "structured_output_rule":
        # Must contain JSON format specification
        if '"label"' not in cleaned:
            cleaned = DEFAULT_COMPONENTS["structured_output_rule"]
    
    return cleaned if len(cleaned) > 50 else current_content  # Keep original if update is too short


# ─── ECO-CrisisPrompt Optimizer ─────────────────────────────────

@dataclass
class ECOCrisisPromptConfig:
    """Configuration for ECO-CrisisPrompt optimizer."""
    # Optimization
    max_iterations: int = 5
    beam_width: int = 4
    train_batch_size: int = 50
    dev_batch_size: int = 100
    
    # Reward weights
    alpha: float = 0.3    # critical_recall weight
    beta: float = 0.1    # cross_event_score (not used in first version)
    gamma: float = 0.05  # uncertainty_abstention_score
    delta: float = 0.05  # parse_success_rate weight
    eta: float = 0.1     # token_cost penalty weight
    mu: float = 0.2      # invalid_output_rate penalty weight
    
    # Search
    num_candidates_per_iteration: int = 3
    
    # Logging
    log_dir: str = "outputs/runs/eco_crisisprompt"
    
    # Model
    model: str = "qwen3.5:27b"
    temperature: float = 0.3
    max_tokens: int = 512
    
    # Few-shot
    num_few_shot: int = 5
    
    # Task
    task: str = "humanitarian"
    
    # Seed
    seed: int = 42
    
    # Ablation flags
    ablation_no_error_taxonomy: bool = False   # If True, use random component selection instead of error-driven
    ablation_no_component_localization: bool = False  # If True, update entire prompt at once (monolithic)
    ablation_no_multi_objective: bool = False  # If True, use only macro_F1 (no critical_recall, etc.)


class ECOCrisisPromptOptimizer:
    """
    ECO-CrisisPrompt: Utility-, Uncertainty-, and Cost-Aware
    Prompt Optimization for Crisis Tweet Classification.
    
    Key innovations:
    1. Component-based prompt structure (not monolithic)
    2. Crisis error taxonomy → component mapping
    3. Multi-objective reward (MF1 + critical recall + uncertainty - cost - invalid rate)
    4. Component-localized updates (only modify affected components)
    """
    
    def __init__(
        self,
        client: LLMClient,
        config: ECOCrisisPromptConfig = None,
    ):
        self.client = client
        self.config = config or ECOCrisisPromptConfig()
        self.log = []
        self.best_components = None
        self.best_score = -1.0
        self.best_examples = None
        self.component_history = []
        self.error_taxonomy_log = []
    
    def evaluate_with_components(
        self,
        components: Dict[str, str],
        examples: Optional[List[CrisisSample]],
        eval_samples: List[CrisisSample],
        task_name: str,
        use_cache: bool = True,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Evaluate a prompt defined by components."""
        is_binary = (task_name == "cb_informativeness")
        task = "informativeness" if is_binary else "humanitarian"
        allowed_labels = INFORMATIVENESS_LABELS if is_binary else HUMANITARIAN_LABELS
        
        # Build system prompt from components
        system = build_component_prompt(components, task=task)
        
        # Add few-shot examples if provided
        if examples:
            system += format_few_shot_examples(examples)
        
        y_true = []
        y_pred = []
        per_sample = []
        
        for sample in eval_samples:
            user = f"Now classify this tweet:\n\n\"{sample.text}\"" if examples else \
                   f"Classify the following tweet:\n\n\"{sample.text}\""
            
            try:
                response, _ = self.client.chat(system, user, use_cache=use_cache)
            except Exception as e:
                y_true.append(sample.label)
                y_pred.append("error")
                per_sample.append({
                    "id": sample.id, "text": sample.text[:200],
                    "gold_label": sample.label, "pred_label": "error",
                    "parse_success": False, "rationale": f"API error: {str(e)[:100]}",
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
    
    def compute_reward(
        self,
        metrics: Dict[str, Any],
        per_sample: List[Dict[str, Any]],
        task_name: str,
        cost_record: Optional[Dict] = None,
    ) -> float:
        """
        Compute multi-objective reward.
        
        R = macro_f1
            + alpha * critical_recall_macro
            + gamma * uncertainty_score
            + delta * parse_success_rate
            - eta * normalized_cost
            - mu * invalid_rate
        """
        is_binary = (task_name == "cb_informativeness")
        
        if is_binary:
            task_score = metrics.get("f1", 0.0)
        else:
            task_score = metrics.get("macro_f1", 0.0)
            crit_r = metrics.get("critical_recall_macro", 0.0)
            task_score = task_score + self.config.alpha * crit_r
        
        # Parse success rate
        parse_ok = sum(1 for r in per_sample if r.get("parse_success", False))
        parse_rate = parse_ok / len(per_sample) if per_sample else 0
        
        # Uncertainty score: proportion of uncertain predictions that were actually hard
        n_uncertain = sum(1 for r in per_sample if r.get("uncertain", False))
        uncertain_rate = n_uncertain / len(per_sample) if per_sample else 0
        
        # Invalid rate
        invalid_rate = 1.0 - parse_rate
        
        # Cost (normalized)
        if cost_record:
            total_tokens = cost_record.get("total_tokens", 0)
            normalized_cost = min(total_tokens / 500000, 1.0)  # Normalize by 500K tokens
        else:
            normalized_cost = 0.0
        
        # Reward
        reward = task_score \
                 + self.config.gamma * (uncertain_rate * 0.1) \
                 + self.config.delta * parse_rate \
                 - self.config.eta * normalized_cost \
                 - self.config.mu * invalid_rate
        
        # Ablation: no multi-objective reward
        if self.config.ablation_no_multi_objective:
            # Use only macro_F1 (or F1 for binary)
            if is_binary:
                reward = metrics.get("f1", 0.0)
            else:
                reward = metrics.get("macro_f1", 0.0)
        
        return reward
    
    def classify_errors(
        self,
        per_sample: List[Dict[str, Any]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Classify prediction errors into crisis error taxonomy.
        
        Returns dict mapping error_type -> list of error samples.
        """
        errors_by_type = defaultdict(list)
        
        for sample in per_sample:
            if sample.get("pred_label") == sample.get("gold_label"):
                continue  # Correct prediction
            
            error_type = classify_error(
                gold_label=sample.get("gold_label", ""),
                pred_label=sample.get("pred_label", ""),
                text=sample.get("text", ""),
                is_uncertain=sample.get("uncertain", False),
                parse_success=sample.get("parse_success", True),
            )
            
            if error_type:
                errors_by_type[error_type].append(sample)
        
        return dict(errors_by_type)
    
    def optimize(
        self,
        train_samples: List[CrisisSample],
        dev_samples: List[CrisisSample],
        task_name: str,
        initial_components: Optional[Dict[str, str]] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Run ECO-CrisisPrompt optimization loop.
        
        Key steps per iteration:
        1. Evaluate current prompt on train batch
        2. Classify errors by crisis error taxonomy
        3. Map errors to affected prompt components
        4. Generate component-localized updates
        5. Evaluate candidates on dev batch
        6. Keep best prompt (beam search)
        """
        rng = random.Random(self.config.seed)
        is_binary = (task_name == "cb_informativeness")
        task = "informativeness" if is_binary else "humanitarian"
        
        # Initialize prompt components
        if initial_components is None:
            current_components = dict(DEFAULT_COMPONENTS)
            # Set label_schema dynamically
            if task == "humanitarian":
                current_components["label_schema"] = "\nThe humanitarian categories are:\n" + \
                    "\n".join(f"  - {lbl}" for lbl in HUMANITARIAN_LABELS)
            else:
                current_components["label_schema"] = "\nThe labels are:\n" + \
                    "\n".join(f"  - {lbl}" for lbl in INFORMATIVENESS_LABELS)
        else:
            current_components = dict(initial_components)
        
        # Select initial few-shot examples
        current_examples = select_few_shot_examples(
            train_samples, k=self.config.num_few_shot, seed=self.config.seed
        )
        
        # Evaluate initial prompt
        initial_metrics, initial_results = self.evaluate_with_components(
            current_components, current_examples, dev_samples, task_name, use_cache=use_cache
        )
        initial_reward = self.compute_reward(initial_metrics, initial_results, task_name)
        
        self.log.append({
            "iteration": 0,
            "component_version": "initial",
            "dev_metrics": initial_metrics,
            "reward": initial_reward,
        })
        
        self.best_components = dict(current_components)
        self.best_examples = current_examples[:]
        self.best_score = initial_reward
        
        print(f"  [ECO-CrisisPrompt] Initial reward: {initial_reward:.4f}")
        if not is_binary:
            print(f"    macro_f1={initial_metrics.get('macro_f1', 'N/A'):.4f}, "
                  f"critical_recall={initial_metrics.get('critical_recall_macro', 'N/A')}")
        
        # Beam search
        beam = [(dict(current_components), current_examples[:], initial_reward)]
        
        for iteration in range(1, self.config.max_iterations + 1):
            print(f"\n  [ECO-CrisisPrompt] Iteration {iteration}/{self.config.max_iterations}")
            
            train_batch = rng.sample(
                train_samples, min(self.config.train_batch_size, len(train_samples))
            )
            dev_batch = rng.sample(
                dev_samples, min(self.config.dev_batch_size, len(dev_samples))
            )
            
            new_candidates = []
            
            for beam_idx, (beam_components, beam_examples, beam_reward) in enumerate(beam):
                print(f"    Beam {beam_idx+1}/{len(beam)}: reward={beam_reward:.4f}")
                
                # Step 1: Evaluate on train batch to find errors
                train_metrics, train_results = self.evaluate_with_components(
                    beam_components, beam_examples, train_batch, task_name, use_cache=use_cache
                )
                
                # Step 2: Classify errors
                errors_by_type = self.classify_errors(train_results)
                
                if not errors_by_type:
                    print(f"      No errors found, keeping current prompt")
                    new_candidates.append((dict(beam_components), beam_examples[:], beam_reward))
                    continue
                
                # Log error distribution
                error_dist = {k: len(v) for k, v in errors_by_type.items()}
                print(f"      Error distribution: {error_dist}")
                self.error_taxonomy_log.append({
                    "iteration": iteration,
                    "beam_idx": beam_idx,
                    "errors": error_dist,
                })
                
                # Step 3: Select top error types by frequency (or random if ablation)
                if self.config.ablation_no_error_taxonomy:
                    # Ablation: random component selection (no error taxonomy)
                    all_components = [c for c in PROMPT_COMPONENTS if c != "structured_output_rule"]
                    selected_components = rng.sample(all_components, min(2, len(all_components)))
                    # Create artificial error-driven candidates with random components
                    top_updates = []
                    all_errors = list(errors_by_type.values())
                    for comp_name in selected_components:
                        top_updates.append((comp_name, all_errors[0] if all_errors else []))
                elif self.config.ablation_no_component_localization:
                    # Ablation: update entire prompt at once (monolithic)
                    # Still use error taxonomy to identify errors, but update ALL components
                    sorted_errors = sorted(errors_by_type.items(), key=lambda x: len(x[1]), reverse=True)
                    top_errors = sorted_errors[:2]
                    all_error_samples = []
                    for error_type, error_samples in top_errors:
                        all_error_samples.extend(error_samples[:3])
                    top_updates = []
                    for comp_name in PROMPT_COMPONENTS:
                        if comp_name != "structured_output_rule":
                            top_updates.append((comp_name, all_error_samples))
                else:
                    sorted_errors = sorted(errors_by_type.items(), key=lambda x: len(x[1]), reverse=True)
                    top_errors = sorted_errors[:2]
                    
                    # Step 4: For each top error type, update affected components
                    top_updates = []
                    for error_type, error_samples in top_errors:
                        affected_components = get_affected_components(error_type)
                        for comp_name in affected_components:
                            top_updates.append((comp_name, error_samples))
                
                for comp_name, error_samples in top_updates:
                        current_content = beam_components.get(comp_name, DEFAULT_COMPONENTS.get(comp_name, ""))
                        
                        # Determine error_type label for logging
                        if self.config.ablation_no_error_taxonomy:
                            error_type_label = "random_component"
                        elif self.config.ablation_no_component_localization:
                            error_type_label = "full_prompt_update"
                        else:
                            # Find which error type mapped to this component
                            error_type_label = "unknown"
                            for et, es in top_errors if not self.config.ablation_no_error_taxonomy else []:
                                if es is error_samples:
                                    error_type_label = et
                                    break
                        
                        # Generate component update (or full prompt update in ablation)
                        if self.config.ablation_no_component_localization:
                            # Ablation: generate ALL component updates, then compose into one candidate
                            # We already have top_updates with all components, so we batch-update
                            all_error_types = list(errors_by_type.keys())
                            updated_content = generate_component_update(
                                self.client, comp_name, current_content,
                                error_types=all_error_types,
                                error_examples=error_samples[:5] if error_samples else [],
                                task=task, use_cache=use_cache
                            )
                        else:
                            updated_content = generate_component_update(
                                self.client, comp_name, current_content,
                                error_types=[error_type_label] if error_type_label not in ("random_component", "unknown") else ["general_error"],
                                error_examples=error_samples[:5],
                                task=task, use_cache=use_cache
                            )
                        
                        # Create candidate with updated component
                        candidate_components = dict(beam_components)
                        candidate_components[comp_name] = updated_content
                        
                        # Evaluate candidate
                        candidate_metrics, candidate_results = self.evaluate_with_components(
                            candidate_components, beam_examples, dev_batch, task_name, use_cache=use_cache
                        )
                        candidate_reward = self.compute_reward(candidate_metrics, candidate_results, task_name)
                        
                        print(f"      Update '{comp_name}' for '{error_type_label}': reward={candidate_reward:.4f}")
                        
                        new_candidates.append((candidate_components, beam_examples[:], candidate_reward))
                        
                        self.log.append({
                            "iteration": iteration,
                            "beam_idx": beam_idx,
                            "error_type": error_type_label,
                            "updated_component": comp_name,
                            "reward": candidate_reward,
                        })
                
                # Also try with different few-shot examples (IDAP-APE inspired)
                new_examples = select_few_shot_examples(
                    train_samples, k=self.config.num_few_shot, seed=self.config.seed + iteration * 100
                )
                ex_metrics, ex_results = self.evaluate_with_components(
                    beam_components, new_examples, dev_batch, task_name, use_cache=use_cache
                )
                ex_reward = self.compute_reward(ex_metrics, ex_results, task_name)
                new_candidates.append((dict(beam_components), new_examples, ex_reward))
                
                print(f"      Random examples: reward={ex_reward:.4f}")
            
            # Keep top beam_width candidates
            new_candidates.sort(key=lambda x: x[2], reverse=True)
            beam = new_candidates[:self.config.beam_width]
            
            best_in_beam = beam[0]
            if best_in_beam[2] > self.best_score:
                self.best_components = dict(best_in_beam[0])
                self.best_examples = best_in_beam[1][:]
                self.best_score = best_in_beam[2]
                print(f"  [ECO-CrisisPrompt] New best reward: {self.best_score:.4f}")
            
            # Log best component state
            self.component_history.append({
                "iteration": iteration,
                "best_reward": self.best_score,
                "components": {k: v[:100] + "..." for k, v in self.best_components.items()},
            })
        
        return {
            "best_components": self.best_components,
            "best_examples": self.best_examples,
            "best_score": self.best_score,
            "initial_score": initial_reward,
            "improvement": self.best_score - initial_reward,
            "max_iterations": self.config.max_iterations,
            "error_taxonomy_log": self.error_taxonomy_log,
            "component_history": self.component_history,
            "log": self.log,
        }