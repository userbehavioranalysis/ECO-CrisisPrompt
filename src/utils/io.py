"""
IO utilities: directory creation, JSONL read/write, JSON load.
"""

import json
import os
from pathlib import Path
from typing import Iterator, Any, Dict, List


def ensure_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def write_jsonl(filepath: str, samples: List[Dict[str, Any]]) -> None:
    """Write list of dicts as JSONL file."""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def read_jsonl(filepath: str) -> List[Dict[str, Any]]:
    """Read JSONL file and return list of dicts."""
    samples = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def iter_jsonl(filepath: str) -> Iterator[Dict[str, Any]]:
    """Lazily iterate over JSONL file."""
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_json(filepath: str) -> Any:
    """Load a single JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(filepath: str, data: Any) -> None:
    """Write data as JSON file."""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_csv(filepath: str, rows: List[Dict[str, Any]]) -> None:
    """Write list of dicts as CSV. Keys from first row determine columns."""
    if not rows:
        return
    ensure_dir(os.path.dirname(filepath))
    keys = list(rows[0].keys())
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(keys) + "\n")
        for row in rows:
            f.write("\t".join(str(row.get(k, "")) for k in keys) + "\n")
