"""
Prompt templates for LLM baselines.

Supports:
  - zero-shot structured JSON
  - few-shot with examples
  - event-context (adds disaster event name/type)
  - self-consistency / multi-prompt voting

All prompts enforce structured JSON output matching CrisisSample schema.
"""

from typing import List, Dict, Optional, Tuple
from ..datasets.schema import CrisisSample


# ─── Label Schemas ──────────────────────────────────────────

HUMANITARIAN_LABELS = [
    "caution_and_advice",
    "displaced_people_and_evacuations",
    "dont_know_cant_judge",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_or_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
]

HUMANITARIAN_LABEL_DESCRIPTIONS = {
    "caution_and_advice": "Warnings, precautions, or advice related to the disaster (e.g., evacuation orders, safety tips).",
    "displaced_people_and_evacuations": "People displaced, evacuated, or seeking shelter due to the disaster.",
    "dont_know_cant_judge": "Cannot determine the humanitarian category from the available information.",
    "infrastructure_and_utility_damage": "Damage to buildings, roads, bridges, power lines, water systems, or other infrastructure.",
    "injured_or_dead_people": "Reports of injuries, casualties, or deaths caused by the disaster.",
    "missing_or_found_people": "People reported missing or found after the disaster.",
    "not_humanitarian": "Not related to humanitarian needs or disaster response (e.g., personal opinions, jokes, unrelated news).",
    "other_relevant_information": "Disaster-related information that does not fit other specific categories (e.g., general updates, weather reports).",
    "requests_or_urgent_needs": "Requests for help, urgent needs for food, water, shelter, medical assistance, or rescue.",
    "rescue_volunteering_or_donation_effort": "Rescue operations, volunteering efforts, donation campaigns, or offers of help.",
    "sympathy_and_support": "Expressions of sympathy, emotional support, prayers, or condolences for disaster victims.",
}

INFORMATIVENESS_LABELS = ["informative", "not_informative"]
INFORMATIVENESS_LABEL_DESCRIPTIONS = {
    "informative": "The tweet contains useful information related to a disaster event (e.g., damage reports, aid requests, situation updates).",
    "not_informative": "The tweet does not contain useful disaster-related information (e.g., personal chatter, unrelated content, spam).",
}


# ─── Output Format Specification ────────────────────────────

JSON_OUTPUT_SPEC = """You MUST respond with ONLY a valid JSON object in the following format:
```json
{
  "label": "<one of the allowed labels>",
  "confidence": <float between 0.0 and 1.0>,
  "uncertain": <true if you cannot confidently determine the label, false otherwise>,
  "rationale": "<brief explanation of your reasoning in one sentence>"
}
```
Do not include any text before or after the JSON object. Do not use markdown code blocks."""


# ─── System Prompts ─────────────────────────────────────────

def build_system_prompt(task: str = "humanitarian") -> str:
    """Build system prompt for crisis tweet classification."""
    if task == "humanitarian":
        labels_str = "\n".join(
            f"  - {lbl}: {HUMANITARIAN_LABEL_DESCRIPTIONS.get(lbl, '')}"
            for lbl in HUMANITARIAN_LABELS
        )
        return f"""You are a crisis informatics expert. Your task is to classify disaster-related tweets into humanitarian categories.

The humanitarian categories are:
{labels_str}

Key principles:
1. Focus on actionable humanitarian information, not general sentiment.
2. "requests_or_urgent_needs" is the highest priority — always flag any indication of people needing help, food, water, shelter, rescue, or medical aid.
3. "injured_or_dead_people" and "missing_or_found_people" are critical — report any mention of casualties.
4. If the tweet is sarcastic, political commentary, or contains only hashtags/URLs without clear humanitarian content, classify as "not_humanitarian".
5. If you are genuinely unsure or the evidence is insufficient, set "uncertain": true and use "dont_know_cant_judge".

{JSON_OUTPUT_SPEC}"""
    else:
        labels_str = "\n".join(
            f"  - {lbl}: {INFORMATIVENESS_LABEL_DESCRIPTIONS.get(lbl, '')}"
            for lbl in INFORMATIVENESS_LABELS
        )
        return f"""You are a crisis informatics expert. Your task is to determine whether a tweet contains informative content related to a disaster event.

The labels are:
{labels_str}

Key principles:
1. "informative" means the tweet provides useful information about a disaster (damage, needs, updates, response).
2. "not_informative" means personal chatter, unrelated content, spam, or promotional material.
3. If you are genuinely unsure, set "uncertain": true.

{JSON_OUTPUT_SPEC}"""


def build_event_context_prompt(event_name: Optional[str] = None,
                                event_type: Optional[str] = None) -> str:
    """Add event context to the system prompt."""
    if not event_name and not event_type:
        return ""
    parts = ["\n\nEvent context for the tweet you are about to classify:"]
    if event_name:
        parts.append(f"- Disaster event: {event_name}")
    if event_type:
        parts.append(f"- Disaster type: {event_type}")
    parts.append("- Use this context ONLY to better understand the tweet content. Do NOT use the event name alone to guess the label.")
    return " ".join(parts)


# ─── Few-Shot Example Selection ─────────────────────────────

def select_few_shot_examples(
    samples: List[CrisisSample],
    k: int = 3,
    seed: int = 42,
    balance: bool = True,
) -> List[CrisisSample]:
    """
    Select k few-shot examples from available samples.

    If balance=True, try to pick diverse labels.
    """
    if len(samples) <= k:
        return samples[:]

    import random
    rng = random.Random(seed)

    if balance:
        # Group by label
        from collections import defaultdict
        by_label = defaultdict(list)
        for s in samples:
            by_label[s.label].append(s)

        # Pick one from each available label, cycling if needed
        labels = list(by_label.keys())
        rng.shuffle(labels)
        selected = []
        label_idx = 0
        while len(selected) < k and labels:
            lbl = labels[label_idx % len(labels)]
            if by_label[lbl]:
                s = rng.choice(by_label[lbl])
                selected.append(s)
                by_label[lbl].remove(s)
            label_idx += 1
        return selected[:k]
    else:
        return rng.sample(samples, min(k, len(samples)))


def format_few_shot_examples(examples: List[CrisisSample]) -> str:
    """Format few-shot examples for inclusion in the prompt."""
    if not examples:
        return ""

    lines = ["\n\nHere are some example classifications:\n"]
    for i, ex in enumerate(examples, 1):
        text_preview = ex.text[:200] + ("..." if len(ex.text) > 200 else "")
        lines.append(f"Example {i}:")
        lines.append(f"  Tweet: \"{text_preview}\"")
        lines.append(f"  Label: \"{ex.label}\"")
        lines.append("")
    return "\n".join(lines)


# ─── Full Prompt Builders ───────────────────────────────────

def build_zero_shot_prompt(
    tweet_text: str,
    task: str = "humanitarian",
    event_name: Optional[str] = None,
    event_type: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Build zero-shot prompt.

    Returns (system_prompt, user_prompt).
    """
    system = build_system_prompt(task)
    if event_name or event_type:
        system += build_event_context_prompt(event_name, event_type)

    user = f"Classify the following tweet:\n\n\"{tweet_text}\""
    return system, user


def build_few_shot_prompt(
    tweet_text: str,
    examples: List[CrisisSample],
    task: str = "humanitarian",
    event_name: Optional[str] = None,
    event_type: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Build few-shot prompt with examples.

    Returns (system_prompt, user_prompt).
    """
    system = build_system_prompt(task)
    if event_name or event_type:
        system += build_event_context_prompt(event_name, event_type)
    system += format_few_shot_examples(examples)

    user = f"Now classify this tweet:\n\n\"{tweet_text}\""
    return system, user


def build_event_context_prompt_full(
    tweet_text: str,
    task: str = "humanitarian",
    event_name: Optional[str] = None,
    event_type: Optional[str] = None,
    examples: Optional[List[CrisisSample]] = None,
) -> Tuple[str, str]:
    """
    Build prompt with event context (and optional few-shot examples).
    Same as zero/few-shot but always includes event context.
    """
    if examples:
        return build_few_shot_prompt(tweet_text, examples, task, event_name, event_type)
    else:
        return build_zero_shot_prompt(tweet_text, task, event_name, event_type)


# ─── Self-Consistency Variants ───────────────────────────────

def build_paraphrased_instructions() -> List[str]:
    """Return paraphrased versions of system instructions for self-consistency."""
    return [
        "You are a disaster response specialist. Classify this crisis-related tweet.",
        "As an emergency management AI, determine the humanitarian category of this tweet.",
        "You are analyzing social media during a disaster. Categorize this tweet.",
    ]
