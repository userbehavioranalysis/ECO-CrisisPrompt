"""Experiment logger for tracking progress."""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional
from .io import ensure_dir


class ExperimentLogger:
    """Simple experiment logger that appends entries to JSONL."""

    def __init__(self, log_dir: str, experiment_name: str):
        ensure_dir(log_dir)
        self.log_path = os.path.join(log_dir, f"{experiment_name}.jsonl")
        self._entries: List[Dict[str, Any]] = []

    def log(self, **kwargs) -> None:
        """Log an entry with timestamp."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            **kwargs,
        }
        self._entries.append(entry)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def log_phase(self, phase: str, status: str, **kwargs) -> None:
        """Log a phase milestone."""
        self.log(event="phase_milestone", phase=phase, status=status, **kwargs)

    def log_stats(self, phase: str, stats: Dict[str, Any]) -> None:
        """Log statistics for a phase."""
        self.log(event="stats", phase=phase, **stats)

    def log_error(self, phase: str, error: str, details: Optional[str] = None) -> None:
        """Log an error."""
        self.log(event="error", phase=phase, error=str(error), details=details)

    def get_entries(self) -> List[Dict[str, Any]]:
        return self._entries
