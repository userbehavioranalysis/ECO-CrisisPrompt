"""
MCTS-ECO: Monte Carlo Tree Search with Large-model expansion + Small-model simulation (evaluator) optimizer.

Architecture C from the project plan:
  - Each node represents a set of prompt components.
  - Selection: Traverses the tree using UCB1.
  - Expansion: Large model (qwen3.5:27b) generates children prompt configurations by modifying components.
  - Simulation (Rollout): Small model (qwen3.5:4b) evaluates the new nodes on a dev mini-batch.
  - Backpropagation: Propagates rewards up the tree.
"""

import copy
import json
import math
import random
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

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
from ..datasets.schema import CrisisSample
from ..prompts.templates import (
    HUMANITARIAN_LABELS,
    INFORMATIVENESS_LABELS,
    format_few_shot_examples,
    select_few_shot_examples,
)
from ..prompts.parser import parse_llm_output
from ..utils.cost import LLMClient
from ..evaluation.metrics import compute_metrics, compute_binary_metrics


# ─── Configuration ───────────────────────────────────────────────

@dataclass
class MCTSConfig:
    """Configuration for MCTS-ECO optimizer."""

    # ── model selection ──────────────────────────────────────
    optimizer_model: str = "qwen3.5:27b"
    evaluator_model: str = "qwen3.5:4b"

    # ── optimization hyperparameters ─────────────────────────
    max_iterations: int = 5    # number of full MCTS searches (runs)
    train_batch_size: int = 50
    dev_batch_size: int = 100

    # ── MCTS parameters ──────────────────────────────────────
    c_exploration: float = 0.5  # UCB exploration constant
    num_children_max: int = 2   # maximum children per expansion

    # ── reward weights ───────────────────────────────────────
    alpha: float = 0.3    # critical_recall weight
    beta: float = 0.1     # cross_event_score (reserved)
    gamma: float = 0.05   # uncertainty_abstention_score
    delta: float = 0.05   # parse_success_rate weight
    eta: float = 0.1      # token_cost penalty weight
    mu: float = 0.2       # invalid_output_rate penalty weight

    # ── LLM generation knobs ─────────────────────────────────
    temperature_optimizer: float = 0.3   # more creative for critique + expansion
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
    log_dir: str = "outputs/runs/mcts_eco"


# ─── MCTS Node ──────────────────────────────────────────────────

class MCTSNode:
    """A node in the Monte Carlo Search Tree, representing a prompt components dict."""

    def __init__(self, components: Dict[str, str], parent: Optional["MCTSNode"] = None):
        self.components = dict(components)
        self.parent = parent
        self.children: List["MCTSNode"] = []
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.reward: float = 0.0  # Evaluated reward of this node

    def is_fully_expanded(self, max_children: int) -> bool:
        return len(self.children) >= max_children

    def get_best_uct_child(self, c_exploration: float) -> "MCTSNode":
        """Select child using UCB1 formula."""
        best_child = None
        best_uct = -float("inf")

        for child in self.children:
            if child.visits == 0:
                # Prioritize unvisited children
                return child
            
            mean_val = child.value_sum / child.visits
            uct = mean_val + c_exploration * math.sqrt(math.log(self.visits) / child.visits)
            if uct > best_uct:
                best_uct = uct
                best_child = child

        return best_child if best_child else self.children[0]


# ─── MCTS-ECO Optimizer ────────────────────────────────────────

class MCTSOptimizer:
    """MCTS-ECO: Monte Carlo Tree Search Optimizer in Architecture C."""

    def __init__(
        self,
        optimizer_client: LLMClient,
        evaluator_client: LLMClient,
        config: MCTSConfig = None,
    ):
        self.optimizer_client = optimizer_client
        self.evaluator_client = evaluator_client
        self.config = config or MCTSConfig()

        self.optimizer_client.model = self.config.optimizer_model
        self.evaluator_client.model = self.config.evaluator_model

        self.log: List[Dict[str, Any]] = []
        self.best_components: Optional[Dict[str, str]] = None
        self.best_score: float = -1.0
        self.best_examples: Optional[List[CrisisSample]] = None
        self.component_history: List[Dict[str, Any]] = []
        self.error_taxonomy_log: List[Dict[str, Any]] = []

    @staticmethod
    def _resolve_task(task_name: str) -> Tuple[str, bool]:
        is_binary = (task_name == "cb_informativeness")
        task = "informativeness" if is_binary else "humanitarian"
        return task, is_binary

    @staticmethod
    def _allowed_labels(task_name: str) -> List[str]:
        _, is_binary = MCTSOptimizer._resolve_task(task_name)
        return INFORMATIVENESS_LABELS if is_binary else HUMANITARIAN_LABELS

    def generate_critique(
        self,
        current_components: Dict[str, str],
        error_by_type: Dict[str, List[Dict[str, Any]]],
        error_examples: List[Dict[str, Any]],
        task: str,
        use_cache: bool = True,
    ) -> str:
        """Use the OPTIMIZER (large model) to produce a natural-language critique."""
        component_lines = []
        for name, content in current_components.items():
            if content:
                preview = content[:300] + ("..." if len(str(content)) > 300 else "")
                component_lines.append(f"[{name}]\n{preview}")
            else:
                component_lines.append(f"[{name}] (empty)")
        components_text = "\n\n".join(component_lines)

        error_dist_lines = []
        for error_type, samples in sorted(
            error_by_type.items(), key=lambda kv: len(kv[1]), reverse=True
        ):
            error_dist_lines.append(f"  - {error_type}: {len(samples)} errors")
        error_dist_text = "\n".join(error_dist_lines) if error_dist_lines else "  (none)"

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
            "and to generate a detailed, actionable critique."
        )

        user = (
            "Analyze the following prompt errors and generate a detailed critique.\n\n"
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

    def _parse_critique_suggestions(
        self, critique: str, affected_components: List[str]
    ) -> Dict[str, str]:
        suggestions: Dict[str, str] = {}
        sugg_block_match = re.search(
            r"SUGGESTIONS?\s*:?\s*\n(.*?)(?:\n\n|\nDIAGNOSIS|\Z)",
            critique, re.DOTALL | re.IGNORECASE,
        )
        if sugg_block_match:
            block = sugg_block_match.group(1)
            for line in block.split("\n"):
                line = line.strip()
                if not line or not line.startswith("-"):
                    continue
                line = re.sub(r"^-\s*", "", line)
                if ": " in line:
                    comp_name_raw, suggestion = line.split(": ", 1)
                    comp_name = comp_name_raw.strip().lower().replace(" ", "_").replace("-", "_")
                    for known in PROMPT_COMPONENTS:
                        if known in comp_name or comp_name in known:
                            suggestions[known] = suggestion.strip()
                            break

        if not suggestions:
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
        updated = dict(current_components)
        suggestion_map = self._parse_critique_suggestions(critique, affected_components)

        for comp_name in affected_components:
            current_content = current_components.get(
                comp_name, DEFAULT_COMPONENTS.get(comp_name, "")
            )
            parsed_suggestion = suggestion_map.get(comp_name, critique[:400])

            component_descriptions = {
                "task_definition": "the main task description and role definition",
                "label_schema": "the label definitions and category descriptions",
                "critical_utility_rule": "rules about prioritizing critical categories",
                "event_context_rule": "rules about using disaster event context to help classification",
                "uncertainty_abstention_rule": "rules about when to output 'uncertain' instead of a confident label",
                "noise_handling_rule": "rules about handling URLs, hashtags, RTs, emoji, and other noise",
                "structured_output_rule": "the JSON output format specification",
                "verification_rule": "rules for self-checking predictions before finalizing",
            }
            comp_desc = component_descriptions.get(comp_name, comp_name)

            system = (
                "You are a crisis informatics and prompt engineering expert. "
                "Your task is to revise one specific component of a classification prompt."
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
            if cleaned.startswith("```"):
                lines = cleaned.split("\n")
                cleaned = "\n".join(
                    lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                )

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

    def evaluate_with_components(
        self,
        components: Dict[str, str],
        examples: Optional[List[CrisisSample]],
        eval_samples: List[CrisisSample],
        task_name: str,
        use_cache: bool = True,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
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

    def compute_reward(
        self,
        metrics: Dict[str, Any],
        per_sample: List[Dict[str, Any]],
        task_name: str,
        cost_record: Optional[Dict[str, Any]] = None,
    ) -> float:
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

    def classify_errors(
        self,
        per_sample: List[Dict[str, Any]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        errors_by_type: Dict[str, List[Dict[str, Any]]] = {}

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
                if error_type not in errors_by_type:
                    errors_by_type[error_type] = []
                errors_by_type[error_type].append(sample)

        return errors_by_type

    def optimize(
        self,
        train_samples: List[CrisisSample],
        dev_samples: List[CrisisSample],
        task_name: str,
        initial_components: Optional[Dict[str, str]] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Run the MCTS-ECO optimization loop using Monte Carlo Tree Search."""
        rng = random.Random(self.config.seed)
        task, is_binary = self._resolve_task(task_name)

        # ── Initialize components ──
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

        # Evaluate initial root prompt
        initial_metrics, initial_results = self.evaluate_with_components(
            current_components, current_examples, dev_samples, task_name,
            use_cache=use_cache,
        )
        initial_reward = self.compute_reward(
            initial_metrics, initial_results, task_name
        )

        # Create search tree root
        root = MCTSNode(current_components)
        root.reward = initial_reward
        root.visits = 1
        root.value_sum = initial_reward

        self.best_components = dict(current_components)
        self.best_examples = list(current_examples)
        self.best_score = initial_reward

        self.log.append({
            "iteration": 0,
            "best_reward": self.best_score,
        })

        print(f"  [MCTS-ECO] Initial reward: {initial_reward:.4f}")

        # Run MCTS iterations
        for iteration in range(1, self.config.max_iterations + 1):
            print(f"\n  [MCTS-ECO] Iteration {iteration}/{self.config.max_iterations}")

            # 1. Selection: select a leaf node using UCT
            node = root
            while node.children:
                node = node.get_best_uct_child(self.config.c_exploration)
            
            print(f"      Selected node visits={node.visits}, score={node.reward:.4f}")

            # 2. Expansion: expand the leaf node
            if node.visits > 0 and not node.is_fully_expanded(self.config.num_children_max):
                # Run forward pass on train_batch using OPTIMIZER to find errors
                train_batch = rng.sample(
                    train_samples, min(self.config.train_batch_size, len(train_samples))
                )
                dev_batch = rng.sample(
                    dev_samples, min(self.config.dev_batch_size, len(dev_samples))
                )

                saved_evaluator = self.evaluator_client
                self.evaluator_client = self.optimizer_client
                try:
                    train_metrics, train_results = self.evaluate_with_components(
                        node.components,
                        current_examples,
                        train_batch,
                        task_name,
                        use_cache=use_cache,
                    )
                finally:
                    self.evaluator_client = saved_evaluator

                errors_by_type = self.classify_errors(train_results)

                if errors_by_type:
                    # Classify and map errors
                    error_dist = {k: len(v) for k, v in errors_by_type.items()}
                    print(f"      Expanding node errors: {error_dist}")
                    self.error_taxonomy_log.append({
                        "iteration": iteration,
                        "errors": error_dist,
                    })

                    # Determine affected components
                    if self.config.ablation_no_error_taxonomy:
                        affected_components = rng.sample(
                            [c for c in PROMPT_COMPONENTS if c != "structured_output_rule"],
                            min(2, len(PROMPT_COMPONENTS) - 1),
                        )
                    elif self.config.ablation_no_component_localization:
                        affected_components = [
                            c for c in PROMPT_COMPONENTS if c != "structured_output_rule"
                        ]
                    else:
                        sorted_errors = sorted(
                            errors_by_type.items(), key=lambda kv: len(kv[1]), reverse=True
                        )
                        affected_set = set()
                        for error_type, _ in sorted_errors[:2]:
                            comps = get_affected_components(error_type)
                            for c in comps:
                                if c != "structured_output_rule":
                                    affected_set.add(c)
                        affected_components = list(affected_set)
                        if not affected_components:
                            affected_components = ["task_definition"]

                    # Generate critique
                    all_error_samples = []
                    for samples in errors_by_type.values():
                        all_error_samples.extend(samples)

                    critique = self.generate_critique(
                        node.components,
                        errors_by_type,
                        all_error_samples,
                        task,
                        use_cache=use_cache,
                    )

                    # Create child nodes by applying variations
                    for c_idx in range(self.config.num_children_max):
                        child_components = self.apply_text_gradient(
                            node.components,
                            critique,
                            affected_components,
                            task,
                            use_cache=use_cache,
                        )
                        child_node = MCTSNode(child_components, parent=node)
                        node.children.append(child_node)

                    print(f"      Expanded {len(node.children)} child nodes.")
                else:
                    print("      No errors found to expand. Re-evaluating current node.")

            # 3. Rollout / Simulation: evaluate child nodes (or current node if no children)
            nodes_to_rollout = node.children if node.children else [node]
            dev_batch = rng.sample(
                dev_samples, min(self.config.dev_batch_size, len(dev_samples))
            )

            rollout_scores = []
            for r_node in nodes_to_rollout:
                metrics, results = self.evaluate_with_components(
                    r_node.components,
                    current_examples,
                    dev_batch,
                    task_name,
                    use_cache=use_cache,
                )
                score = self.compute_reward(metrics, results, task_name)
                r_node.reward = score
                rollout_scores.append(score)

                # Update global best if improved
                if score > self.best_score:
                    self.best_components = dict(r_node.components)
                    self.best_score = score
                    self.best_examples = list(current_examples)
                    print(f"      ★ New global best score: {self.best_score:.4f}")

            # 4. Backpropagation: propagate rollout score(s) up the tree
            for r_node, score in zip(nodes_to_rollout, rollout_scores):
                curr = r_node
                while curr is not None:
                    curr.visits += 1
                    curr.value_sum += score
                    curr = curr.parent

            self.log.append({
                "iteration": iteration,
                "best_score": self.best_score,
            })

            self.component_history.append({
                "iteration": iteration,
                "best_reward": self.best_score,
            })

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
