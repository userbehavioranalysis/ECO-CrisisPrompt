"""
JSON output parser for LLM responses.

Handles:
  - Standard JSON parsing
  - JSON in markdown code blocks (```json ... ```)
  - Common failure modes (unclosed braces, trailing commas)
  - Label validation and normalization
"""

import json
import re
from typing import Optional, Dict, Any, Tuple, List


def parse_llm_output(
    raw_output: str,
    allowed_labels: List[str],
    default_label: str = "dont_know_cant_judge",
) -> Dict[str, Any]:
    """
    Parse LLM output into structured prediction.

    Args:
        raw_output: Raw string output from LLM.
        allowed_labels: List of valid label strings.
        default_label: Fallback label when parsing fails.

    Returns:
        Dict with keys:
            label (str): predicted label
            confidence (float): 0.0-1.0
            uncertain (bool): whether the LLM flagged uncertainty
            rationale (str): reasoning text
            parse_success (bool): whether JSON was successfully parsed
            raw_output (str): original output (for debugging)
    """
    result = {
        "label": default_label,
        "confidence": 0.0,
        "uncertain": True,
        "rationale": "",
        "parse_success": False,
        "raw_output": raw_output,
    }

    # Step 1: Extract JSON from possible markdown code blocks
    json_str = _extract_json(raw_output)
    if not json_str:
        result["rationale"] = "Failed to extract JSON from LLM output"
        return result

    # Step 2: Parse JSON
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError:
        # Try to fix common issues
        fixed = _fix_json(json_str)
        if fixed:
            try:
                parsed = json.loads(fixed)
            except json.JSONDecodeError:
                result["rationale"] = f"JSON parse error: could not fix"
                return result
        else:
            result["rationale"] = f"JSON parse error"
            return result

    if not isinstance(parsed, dict):
        result["rationale"] = "Parsed JSON is not a dict"
        return result

    # Step 3: Extract fields
    label = str(parsed.get("label", "")).strip()
    confidence = _safe_float(parsed.get("confidence", 0.5))
    uncertain = _safe_bool(parsed.get("uncertain", False))
    rationale = str(parsed.get("rationale", ""))[:500]

    # Step 4: Normalize and validate label
    normalized_label = _normalize_label(label, allowed_labels)
    if normalized_label is None:
        normalized_label = default_label
        uncertain = True
        rationale = f"Unknown label '{label}'. " + rationale

    result["label"] = normalized_label
    result["confidence"] = confidence
    result["uncertain"] = uncertain
    result["rationale"] = rationale
    result["parse_success"] = True

    return result


def _extract_json(text: str) -> Optional[str]:
    """Extract JSON object from text, including from code blocks."""
    text = text.strip()

    # Try to find JSON in ```json ... ``` blocks
    code_block_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
    if code_block_match:
        return code_block_match.group(1).strip()

    # Try to find the outermost { ... }
    brace_match = re.search(r'\{.*\}', text, re.DOTALL)
    if brace_match:
        return brace_match.group(0).strip()

    return None


def _fix_json(json_str: str) -> Optional[str]:
    """Attempt to fix common JSON formatting errors."""
    fixed = json_str

    # Remove trailing commas before ] or }
    fixed = re.sub(r',\s*([}\]])', r'\1', fixed)

    # Try to close unclosed braces
    open_braces = fixed.count('{') - fixed.count('}')
    open_brackets = fixed.count('[') - fixed.count(']')
    if open_braces > 0:
        fixed += '}' * open_braces
    if open_brackets > 0:
        fixed += ']' * open_brackets

    # Remove BOM or non-JSON prefix
    bracket_idx = fixed.find('{')
    if bracket_idx > 0 and bracket_idx < 20:
        fixed = fixed[bracket_idx:]

    # Try to remove truncated content at the end
    if fixed.endswith('"') or fixed.endswith(':') or fixed.endswith(','):
        fixed = fixed.rstrip(',:') + '}'

    return fixed if fixed != json_str else None


def _normalize_label(label: str, allowed_labels: List[str]) -> Optional[str]:
    """
    Normalize a label string to match an allowed label.
    Returns None if no match found.
    """
    label_lower = label.lower().strip().replace(" ", "_").replace("-", "_")

    # Exact match
    if label_lower in allowed_labels:
        return label_lower

    # Map common LLM output variations
    variations = {
        "not_humanitarian": ["not_humanitarian", "not humanitarian", "non_humanitarian",
                             "irrelevant", "unrelated", "other", "none"],
        "requests_or_urgent_needs": ["requests_or_urgent_needs", "urgent_needs", "requests",
                                      "request", "urgent", "need", "needs"],
        "infrastructure_and_utility_damage": ["infrastructure_and_utility_damage",
                                               "infrastructure_damage", "damage", "destroyed"],
        "injured_or_dead_people": ["injured_or_dead_people", "casualties", "dead", "killed",
                                    "injured", "death"],
        "missing_or_found_people": ["missing_or_found_people", "missing", "found"],
        "rescue_volunteering_or_donation_effort": ["rescue_volunteering_or_donation_effort",
                                                    "rescue", "volunteer", "donation", "help"],
        "caution_and_advice": ["caution_and_advice", "caution", "advice", "warning"],
        "sympathy_and_support": ["sympathy_and_support", "sympathy", "support", "prayers"],
        "displaced_people_and_evacuations": ["displaced_people_and_evacuations",
                                              "displaced", "evacuation", "evacuated"],
        "other_relevant_information": ["other_relevant_information", "other_relevant",
                                        "relevant", "information", "general"],
        "dont_know_cant_judge": ["dont_know_cant_judge", "uncertain", "unknown", "unclear",
                                  "cannot_determine"],
        "informative": ["informative", "yes", "true", "relevant"],
        "not_informative": ["not_informative", "not informative", "no", "false", "irrelevant"],
    }

    for canonical, variants in variations.items():
        if label_lower in variants:
            return canonical
        # Check if any variant is a substring
        for v in variants:
            if v in label_lower or label_lower in v:
                return canonical

    return None


def _safe_float(val: Any) -> float:
    """Safely convert to float, clamped to [0, 1]."""
    try:
        f = float(val)
        return max(0.0, min(1.0, f))
    except (ValueError, TypeError):
        return 0.5


def _safe_bool(val: Any) -> bool:
    """Safely convert to bool."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() in ("true", "yes", "1")
    if isinstance(val, (int, float)):
        return bool(val)
    return False


def compute_parse_stats(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute parsing statistics from a list of parse results.

    Returns:
        parse_success_rate, avg_confidence, uncertain_rate, etc.
    """
    n = len(results)
    if n == 0:
        return {}

    n_success = sum(1 for r in results if r.get("parse_success", False))
    n_uncertain = sum(1 for r in results if r.get("uncertain", False))
    confidences = [r.get("confidence", 0) for r in results if r.get("parse_success")]

    return {
        "total": n,
        "parse_success": n_success,
        "parse_success_rate": n_success / n if n > 0 else 0,
        "uncertain_count": n_uncertain,
        "uncertain_rate": n_uncertain / n if n > 0 else 0,
        "avg_confidence": sum(confidences) / len(confidences) if confidences else 0,
    }
