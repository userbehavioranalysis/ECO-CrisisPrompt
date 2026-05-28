"""
TextGrad-ECO: Large-model critique + Small-model evaluation optimizer.

Architecture C from the project plan:
  - Large model (optimizer, e.g. qwen3.5:27b): diagnoses errors, generates
    text-gradients (critiques), and produces candidate prompt modifications.
  - Small model (evaluator, e.g. qwen3.5:4b): evaluates every candidate on
    a dev batch; the best candidate (by small-model score) is selected.

This decouples generation capacity from evaluation throughput.
"""

import copy
import json
import random
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from .eco_crisis_prompt import (
    CRISIS_ERROR_TYPES,
    ERROR_TO_COMPONENT,
    PROMPT_COMPONENTS,
    DEFAULT_COMPONENTS,
    classify_error,
    get_affected_components,
    build_component_prompt,
    generate_component_update,
)
from ..datasets.schema import CrisisSample, CRITICAL_CLASSES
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


# ─── Configuration ───────────────────────────────────────────────

@dataclass
class TextGradConfig:
    """Configuration for TextGrad-ECO optimizer.

    Two-model architecture: optimizer_model (large, generates critiques +
    candidates) and evaluator_model (small, scores candidates).
    """

    # ── model selection ──────────────────────────────────────
    optimizer_model: str = "qwen3.5:27b"
    evaluator_model: str = "qwen3.5:4b"

    # ── optimization hyperparameters ─────────────────────────
    max_iterations: int = 5
    patience: int = 2          # consecutive iterations without improvement → early-stop
    num_candidates_per_iteration: int = 2  # candidates generated per iteration
    train_batch_size: int = 50
    dev_batch_size: int = 100

    # ── reward weights (same as ECOCrisisPrompt) ─────────────
    alpha: float = 0.3    # critical_recall weight
    beta: float = 0.1     # cross_event_score (reserved)
    gamma: float = 0.05   # uncertainty_abstention_score
    delta: float = 0.05   # parse_success_rate weight
    eta: float = 0.1      # token_cost penalty weight
    mu: float = 0.2       # invalid_output_rate penalty weight

    # ── LLM generation knobs ─────────────────────────────────
    temperature_optimizer: float = 0.3   # more creative for critique + candidates
    temperature_evaluator: float = 0.0   # deterministic for scoring
    max_tokens: int = 512

    # ── few-shot ─────────────────────────────────────────────
    num_few_shot: int = 5

    # ── task / seed ──────────────────────────────────────────
    task: str = "humanitarian"
    seed: int = 42

    # ── ablation flags ───────────────────────────────────────
    ablation_no_error_taxonomy: bool = False
    ablation_no_component_localization: bool = False
    ablation_no_multi_objective: bool = False

    # ── logging ──────────────────────────────────────────────
    log_dir: str = "outputs/runs/textgrad_eco"


# ─── TextGrad-ECO Optimizer ──────────────────────────────────────

class TextGradOptimizer:
    """TextGrad-ECO: Large model generates text-gradient, small model evaluates.

    Algorithm per iteration:
      1. Forward pass: large model classifies train-batch → collect errors.
      2. Error taxonomy: classify errors → map to components.
      3. Critique (large model): generate natural-language diagnosis + suggestions
         ("text gradient").
      4. Apply gradient (large model): produce `num_candidates_per_iteration`
         modified-component sets from the critique.
      5. Evaluate (small model): score every candidate on dev-batch.
      6. Select best candidate by small-model reward.
      7. Patience-based early stopping.
    """

    def __init__(
        self,
        optimizer_client: LLMClient,
        evaluator_client: LLMClient,
        config: TextGradConfig = None,
    ):
        """Initialise with two *distinct* LLMClient instances.

        Args:
            optimizer_client: large-model client (critique + candidate generation).
            evaluator_client: small-model client (candidate scoring).
            config: TextGradConfig or default.
        """
        self.optimizer_client = optimizer_client
        self.evaluator_client = evaluator_client
        self.config = config or TextGradConfig()

        # Ensure the two clients use the configured models
        self.optimizer_client.model = self.config.optimizer_model
        self.evaluator_client.model = self.config.evaluator_model

        # State
        self.log: List[Dict[str, Any]] = []
        self.best_components: Optional[Dict[str, str]] = None
        self.best_score: float = -1.0
        self.best_examples: Optional[List[CrisisSample]] = None
        self.component_history: List[Dict[str, Any]] = []
        self.error_taxonomy_log: List[Dict[str, Any]] = []

    # ── helper: resolve task string ──────────────────────────────

    @staticmethod
    def _resolve_task(task_name: str) -> Tuple[str, bool]:
        """Return (task_key, is_binary)."""
        is_binary = (task_name == "cb_informativeness")
        task = "informativeness" if is_binary else "humanitarian"
        return task, is_binary

    # ── helper: allowed labels ───────────────────────────────────

    @staticmethod
    def _allowed_labels(task_name: str) -> List[str]:
        _, is_binary = TextGradOptimizer._resolve_task(task_name)
        return INFORMATIVENESS_LABELS if is_binary else HUMANITARIAN_LABELS

    # ── Critique generation (Text Gradient) ──────────────────────

    def generate_critique(
        self,
        current_components: Dict[str, str],
        error_by_type: Dict[str, List[Dict[str, Any]]],
        error_examples: List[Dict[str, Any]],
        task: str,
        use_cache: bool = True,
    ) -> str:
        """Use the OPTIMIZER (large model) to produce a natural-language critique.

        The critique serves as a "text gradient" — it describes what is wrong
        with the current prompt and suggests specific improvements.
        """
        # Build a compact description of current components
        component_lines = []
        for name, content in current_components.items():
            if content:
                preview = content[:300] + ("..." if len(str(content)) > 300 else "")
                component_lines.append(f"[{name}]\n{preview}")
            else:
                component_lines.append(f"[{name}] (empty)")
        components_text = "\n\n".join(component_lines)

        # Error distribution summary
        error_dist_lines = []
        for error_type, samples in sorted(
            error_by_type.items(), key=lambda kv: len(kv[1]), reverse=True
        ):
            error_dist_lines.append(f"  - {error_type}: {len(samples)} errors")
        error_dist_text = "\n".join(error_dist_lines) if error_dist_lines else "  (none)"

        # Top-5 error examples
        example_lines = []
        for i, e in enumerate(error_examples[:5]):
            example_lines.append(
                f"Example {i + 1}:\n"
                f"  Tweet: \"{e.get('text', '')[:200]}\"\n"
                f"  Gold label: {e.get('gold_label', '?')}\n"
                f"  Predicted: {e.get('pred_label', '?')}"
            )
        examples_text = "\n\n".join(example_lines) if example_lines else "  (none)"

        system = (
            "You are a crisis informatics and prompt engineering expert. "
            "Your job is to diagnose why a classification prompt is making errors "
            "and to generate a detailed, actionable critique (a text gradient)."
        )

        user = (
            "Analyze the following prompt errors and generate a detailed critique "
            "(text gradient).\n\n"
            f"Current prompt components:\n{components_text}\n\n"
            f"Error distribution:\n{error_dist_text}\n\n"
            f"Top misclassified examples:\n{examples_text}\n\n"
            "For each error type, explain what the prompt is missing or getting wrong. "
            "Then suggest specific, actionable improvements for the affected components.\n\n"
            "Format your response as:\n"
            "DIAGNOSIS: [overall diagnosis of what is wrong]\n\n"
            "SUGGESTIONS:\n"
            "- [component_name]: [specific, actionable improvement]\n"
            "- [component_name]: [specific, actionable improvement]\n"
            "..."
        )

        response, _ = self.optimizer_client.chat(system, user, use_cache=use_cache)
        return response.strip()

    # ── Apply text gradient → candidate components ───────────────

    def _parse_critique_suggestions(
        self, critique: str, affected_components: List[str]
    ) -> Dict[str, str]:
        """Extract per-component suggestions from critique text.

        Returns dict mapping component_name → suggestion_text.
        Falls back gracefully when parsing is imperfect.
        """
        suggestions: Dict[str, str] = {}

        # Try structured parse: "SUGGESTIONS:" block with "- [name]: text"
        sugg_block_match = re.search(
            r"SUGGESTIONS?\s*:?\s*\n(.*?)(?:\n\n|\nDIAGNOSIS|\Z)",
            critique, re.DOTALL | re.IGNORECASE,
        )
        if sugg_block_match:
            block = sugg_block_match.group(1)
            # Each suggestion line: "- component_name: suggestion text"
            for line in block.split("\n"):
                line = line.strip()
                if not line or not line.startswith("-"):
                    continue
                # Remove leading "- " or "-"
                line = re.sub(r"^-\s*", "", line)
                # Try to split at first ": "
                if ": " in line:
                    comp_name_raw, suggestion = line.split(": ", 1)
                    comp_name = comp_name_raw.strip().lower().replace(" ", "_").replace("-", "_")
                    # Map to known component names
                    for known in PROMPT_COMPONENTS:
                        if known in comp_name or comp_name in known:
                            suggestions[known] = suggestion.strip()
                            break

        # If we got nothing useful, do a looser fallback
        if not suggestions:
            # Split critique into paragraphs; treat each as a suggestion for a component
            paragraphs = [p.strip() for p in critique.split("\n\n") if p.strip()]
            comp_idx = 0
            for para in paragraphs:
                if len(para) < 20 or "DIAGNOSIS" in para[:30].upper():
                    continue
                if comp_idx < len(affected_components):
                    suggestions[affected_components[comp_idx]] = para[:500]
                    comp_idx += 1

        return suggestions

    def apply_text_gradient(
        self,
        current_components: Dict[str, str],
        critique: str,
        affected_components: List[str],
        task: str,
        use_cache: bool = True,
    ) -> Dict[str, str]:
        """Use the OPTIMIZER (large model) to modify specific components.

        For each affected component, the large model is prompted with the
        current content, the critique, and the error types, then asked to
        produce an improved version.

        Returns a *new* components dict (current_components is not mutated).
        """
        updated = dict(current_components)

        # Parse suggestion fragments from the critique
        suggestion_map = self._parse_critique_suggestions(critique, affected_components)

        for comp_name in affected_components:
            current_content = current_components.get(
                comp_name, DEFAULT_COMPONENTS.get(comp_name, "")
            )
            parsed_suggestion = suggestion_map.get(comp_name, critique[:400])

            component_descriptions = {
                "task_definition": "the main task description and role definition",
                "label_schema": "the label definitions and category descriptions",
                "critical_utility_rule": (
                    "rules about prioritizing critical categories like urgent needs, "
                    "casualties, and missing persons"
                ),
                "event_context_rule": (
                    "rules about using disaster event context to help classification"
                ),
                "uncertainty_abstention_rule": (
                    "rules about when to output 'uncertain' instead of a confident label"
                ),
                "noise_handling_rule": (
                    "rules about handling URLs, hashtags, RTs, emoji, and other noise"
                ),
                "structured_output_rule": "the JSON output format specification",
                "verification_rule": "rules for self-checking predictions before finalizing",
            }
            comp_desc = component_descriptions.get(comp_name, comp_name)

            system = (
                "You are a crisis informatics and prompt engineering expert. "
                "Your task is to revise one specific component of a classification prompt "
                "based on expert critique."
            )

            user = (
                f"You are improving the prompt component '{comp_name}' ({comp_desc}).\n\n"
                f"Current content of this component:\n---\n{current_content}\n---\n\n"
                f"Expert critique / suggestion:\n{parsed_suggestion}\n\n"
                f"Produce an improved version of ONLY component '{comp_name}'.\n"
                f"Keep the same style and scope. Only change what is necessary to address "
                f"the critique. Output ONLY the improved component text, nothing else."
            )

            try:
                response, _ = self.optimizer_client.chat(
                    system, user, use_cache=use_cache
                )
            except Exception:
                # Fallback: use the existing component-update generator
                updated[comp_name] = generate_component_update(
                    self.optimizer_client,
                    comp_name,
                    current_content,
                    error_types=["general_error"],
                    error_examples=[],
                    task=task,
                    use_cache=use_cache,
                )
                continue

            cleaned = response.strip()
            # Strip markdown fences if present
            if cleaned.startswith("```"):
                lines = cleaned.split("\n")
                cleaned = "\n".join(
                    lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                )

            # Guard: too-short response → fallback
            if len(cleaned) < 20:
                cleaned = generate_component_update(
                    self.optimizer_client,
                    comp_name,
                    current_content,
                    error_types=["general_error"],
                    error_examples=[],
                    task=task,
                    use_cache=use_cache,
                )

            updated[comp_name] = cleaned

        return updated

    # ── Evaluation with components (uses EVALUATOR client) ───────

    def evaluate_with_components(
        self,
        components: Dict[str, str],
        examples: Optional[List[CrisisSample]],
        eval_samples: List[CrisisSample],
        task_name: str,
        use_cache: bool = True,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Evaluate a component-based prompt using the EVALUATOR (small model).

        Identical logic to ECOCrisisPromptOptimizer.evaluate_with_components,
        but routes ALL LLM calls through self.evaluator_client.
        """
        task, is_binary = self._resolve_task(task_name)
        allowed_labels = self._allowed_labels(task_name)

        system = build_component_prompt(components, task=task)
        if examples:
            system += format_few_shot_examples(examples)

        y_true: List[str] = []
        y_pred: List[str] = []
        per_sample: List[Dict[str, Any]] = []

        for sample in eval_samples:
            if examples:
                user = f'Now classify this tweet:\n\n"{sample.text}"'
            else:
                user = f'Classify the following tweet:\n\n"{sample.text}"'

            try:
                response, _ = self.evaluator_client.chat(
                    system, user, use_cache=use_cache
                )
            except Exception as e:
                y_true.append(sample.label)
                y_pred.append("error")
                per_sample.append({
                    "id": sample.id,
                    "text": sample.text[:200],
                    "gold_label": sample.label,
                    "pred_label": "error",
                    "parse_success": False,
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
            metrics = compute_binary_metrics(
                y_true, y_pred, positive_label="informative"
            )
        else:
            metrics = compute_metrics(y_true, y_pred, labels=allowed_labels)

        return metrics, per_sample

    # ── Multi-objective reward ───────────────────────────────────

    def compute_reward(
        self,
        metrics: Dict[str, Any],
        per_sample: List[Dict[str, Any]],
        task_name: str,
        cost_record: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Compute multi-objective reward.

        R = task_score
            + alpha * critical_recall_macro
            + gamma * (uncertain_rate * 0.1)
            + delta * parse_rate
            - eta * normalized_cost
            - mu * invalid_rate
        """
        _, is_binary = self._resolve_task(task_name)

        if is_binary:
            task_score = metrics.get("f1", 0.0)
        else:
            task_score = metrics.get("macro_f1", 0.0)
            crit_r = metrics.get("critical_recall_macro", 0.0)
            task_score += self.config.alpha * crit_r

        parse_ok = sum(1 for r in per_sample if r.get("parse_success", False))
        parse_rate = parse_ok / len(per_sample) if per_sample else 0.0
        invalid_rate = 1.0 - parse_rate

        n_uncertain = sum(1 for r in per_sample if r.get("uncertain", False))
        uncertain_rate = n_uncertain / len(per_sample) if per_sample else 0.0

        if cost_record:
            total_tokens = cost_record.get("total_tokens", 0)
            normalized_cost = min(total_tokens / 500_000, 1.0)
        else:
            normalized_cost = 0.0

        reward = (
            task_score
            + self.config.gamma * (uncertain_rate * 0.1)
            + self.config.delta * parse_rate
            - self.config.eta * normalized_cost
            - self.config.mu * invalid_rate
        )

        if self.config.ablation_no_multi_objective:
            if is_binary:
                reward = metrics.get("f1", 0.0)
            else:
                reward = metrics.get("macro_f1", 0.0)

        return reward

    # ── Error classification ─────────────────────────────────────

    def classify_errors(
        self,
        per_sample: List[Dict[str, Any]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Classify prediction errors into crisis error taxonomy."""
        errors_by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for sample in per_sample:
            if sample.get("pred_label") == sample.get("gold_label"):
                continue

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

    # ── Main optimization loop ───────────────────────────────────

    def optimize(
        self,
        train_samples: List[CrisisSample],
        dev_samples: List[CrisisSample],
        task_name: str,
        initial_components: Optional[Dict[str, str]] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Run the TextGrad-ECO optimization loop.

        Architecture-C workflow:
          1. Initialise components → evaluate initial prompt with EVALUATOR.
          2. Per iteration:
             a. Large model forward-pass on train-batch → collect errors.
             b. Classify errors → error_by_type.
             c. Large model generates critique (text gradient).
             d. Large model generates K candidates via apply_text_gradient.
             e. Small model scores every candidate on dev-batch.
             f. Select best candidate → update best / patience.
             g. Early-stop if patience exhausted.
          3. Return best components + log.
        """
        rng = random.Random(self.config.seed)
        task, is_binary = self._resolve_task(task_name)

        # ── 1. Initialise components ──────────────────────────
        if initial_components is None:
            current_components = dict(DEFAULT_COMPONENTS)
            if task == "humanitarian":
                current_components["label_schema"] = (
                    "\nThe humanitarian categories are:\n"
                    + "\n".join(f"  - {lbl}" for lbl in HUMANITARIAN_LABELS)
                )
            else:
                current_components["label_schema"] = (
                    "\nThe labels are:\n"
                    + "\n".join(f"  - {lbl}" for lbl in INFORMATIVENESS_LABELS)
                )
        else:
            current_components = dict(initial_components)

        current_examples = select_few_shot_examples(
            train_samples, k=self.config.num_few_shot, seed=self.config.seed
        )

        # ── 2. Evaluate initial prompt (EVALUATOR) ────────────
        initial_metrics, initial_results = self.evaluate_with_components(
            current_components, current_examples, dev_samples, task_name,
            use_cache=use_cache,
        )
        initial_reward = self.compute_reward(
            initial_metrics, initial_results, task_name
        )

        self.log.append({
            "iteration": 0,
            "component_version": "initial",
            "dev_metrics": initial_metrics,
            "reward": initial_reward,
        })

        self.best_components = dict(current_components)
        self.best_examples = list(current_examples)
        self.best_score = initial_reward

        print(f"  [TextGrad-ECO] Initial reward: {initial_reward:.4f}")
        if not is_binary:
            print(
                f"    macro_f1={initial_metrics.get('macro_f1', 'N/A'):.4f}, "
                f"critical_recall={initial_metrics.get('critical_recall_macro', 'N/A')}"
            )

        # ── 3. Iterative optimisation ─────────────────────────
        patience_counter = 0
        current_best_components = dict(current_components)
        current_best_examples = list(current_examples)
        current_best_reward = initial_reward

        for iteration in range(1, self.config.max_iterations + 1):
            print(
                f"\n  [TextGrad-ECO] Iteration {iteration}/"
                f"{self.config.max_iterations}"
            )

            # (a) Sample batches
            train_batch = rng.sample(
                train_samples,
                min(self.config.train_batch_size, len(train_samples)),
            )
            dev_batch = rng.sample(
                dev_samples,
                min(self.config.dev_batch_size, len(dev_samples)),
            )

            # (b) Forward pass on train batch with OPTIMIZER (large model)
            # We temporarily swap the evaluator_client to use the optimizer
            # so the forward pass mirrors what the large model "sees".
            saved_evaluator = self.evaluator_client
            self.evaluator_client = self.optimizer_client
            try:
                train_metrics, train_results = self.evaluate_with_components(
                    current_components,
                    current_examples,
                    train_batch,
                    task_name,
                    use_cache=use_cache,
                )
            finally:
                self.evaluator_client = saved_evaluator

            # (c) Classify errors
            errors_by_type = self.classify_errors(train_results)

            if not errors_by_type:
                print("      No errors found; keeping current prompt.")
                self.log.append({
                    "iteration": iteration,
                    "event": "no_errors",
                    "reward": current_best_reward,
                })
                patience_counter += 1
                if patience_counter >= self.config.patience:
                    print("  [TextGrad-ECO] Patience exhausted (no more errors).")
                    break
                continue

            error_dist = {k: len(v) for k, v in errors_by_type.items()}
            print(f"      Error distribution: {error_dist}")
            self.error_taxonomy_log.append({
                "iteration": iteration,
                "errors": error_dist,
            })

            # Gather top error examples for critique
            all_error_samples: List[Dict[str, Any]] = []
            for samples in errors_by_type.values():
                all_error_samples.extend(samples)
            # Sort by frequency
            sorted_errors = sorted(
                errors_by_type.items(), key=lambda kv: len(kv[1]), reverse=True
            )

            # (d) Determine affected components
            if self.config.ablation_no_error_taxonomy:
                affected_components = rng.sample(
                    [c for c in PROMPT_COMPONENTS if c != "structured_output_rule"],
                    min(3, len(PROMPT_COMPONENTS) - 1),
                )
                error_summary = list(errors_by_type.keys())
            elif self.config.ablation_no_component_localization:
                affected_components = [
                    c for c in PROMPT_COMPONENTS if c != "structured_output_rule"
                ]
                error_summary = list(errors_by_type.keys())
            else:
                # Normal path: map top errors → affected components
                affected_set: set = set()
                error_summary: List[str] = []
                for error_type, _ in sorted_errors[:3]:
                    comps = get_affected_components(error_type)
                    for c in comps:
                        if c != "structured_output_rule":
                            affected_set.add(c)
                    error_summary.append(error_type)
                affected_components = list(affected_set)
                if not affected_components:
                    affected_components = ["task_definition"]

            print(f"      Affected components: {affected_components}")

            # (e) Generate critique (large model) → text gradient
            critique = self.generate_critique(
                current_components,
                errors_by_type,
                all_error_samples,
                task,
                use_cache=use_cache,
            )
            print(
                f"      Critique generated ({len(critique)} chars): "
                f"{critique[:120]}..."
            )

            # (f) Generate candidates (large model) + evaluate (small model)
            candidates: List[Tuple[Dict[str, str], float, List[Dict[str, Any]]]] = []

            for cand_idx in range(self.config.num_candidates_per_iteration):
                # Slightly varied random seed per candidate for diversity
                candidate_seed = self.config.seed + iteration * 100 + cand_idx

                candidate_components = self.apply_text_gradient(
                    current_components,
                    critique,
                    affected_components,
                    task,
                    use_cache=use_cache,
                )

                cand_metrics, cand_results = self.evaluate_with_components(
                    candidate_components,
                    current_examples,
                    dev_batch,
                    task_name,
                    use_cache=use_cache,
                )
                cand_reward = self.compute_reward(
                    cand_metrics, cand_results, task_name
                )

                candidates.append((candidate_components, cand_reward, [cand_metrics]))
                print(
                    f"      Candidate {cand_idx + 1}: "
                    f"reward={cand_reward:.4f}"
                )

                self.log.append({
                    "iteration": iteration,
                    "candidate_idx": cand_idx,
                    "reward": cand_reward,
                    "metrics_summary": {
                        k: v for k, v in cand_metrics.items()
                        if isinstance(v, (int, float))
                    },
                })

            # Also try with fresh few-shot examples (IDAP-APE inspired diversity)
            new_examples = select_few_shot_examples(
                train_samples,
                k=self.config.num_few_shot,
                seed=self.config.seed + iteration * 100,
            )
            ex_metrics, ex_results = self.evaluate_with_components(
                current_components,
                new_examples,
                dev_batch,
                task_name,
                use_cache=use_cache,
            )
            ex_reward = self.compute_reward(ex_metrics, ex_results, task_name)
            candidates.append((dict(current_components), ex_reward, [ex_metrics]))
            print(f"      Random-example variant: reward={ex_reward:.4f}")

            # (g) Select best candidate
            candidates.sort(key=lambda x: x[1], reverse=True)
            best_candidate = candidates[0]
            best_cand_components, best_cand_reward, _ = best_candidate

            if best_cand_reward > current_best_reward:
                current_best_components = best_cand_components
                current_best_reward = best_cand_reward
                patience_counter = 0
                print(
                    f"      ✓ New best: reward={current_best_reward:.4f} "
                    f"(Δ={current_best_reward - initial_reward:+.4f})"
                )
            else:
                patience_counter += 1
                print(
                    f"      No improvement (patience {patience_counter}/"
                    f"{self.config.patience})"
                )

            # Update global best if improved
            if current_best_reward > self.best_score:
                self.best_components = dict(current_best_components)
                self.best_score = current_best_reward
                self.best_examples = list(current_examples)

            # Update current prompt for next iteration (always use best so far)
            current_components = dict(current_best_components)
            current_examples = list(current_examples)

            # (h) Early stop
            self.component_history.append({
                "iteration": iteration,
                "best_reward": self.best_score,
                "current_reward": current_best_reward,
                "components_preview": {
                    k: (v[:100] + "..." if isinstance(v, str) and len(v) > 100 else v)
                    for k, v in self.best_components.items()
                },
            })

            if patience_counter >= self.config.patience:
                print(
                    "  [TextGrad-ECO] Early stop: no improvement for "
                    f"{self.config.patience} iterations."
                )
                break

        # ── 4. Return results ──────────────────────────────────
        return {
            "best_components": self.best_components,
            "best_examples": self.best_examples,
            "best_score": self.best_score,
            "initial_score": initial_reward,
            "improvement": self.best_score - initial_reward,
            "max_iterations": self.config.max_iterations,
            "actual_iterations": len(self.component_history) + 1,
            "error_taxonomy_log": self.error_taxonomy_log,
            "component_history": self.component_history,
            "log": self.log,
        }
