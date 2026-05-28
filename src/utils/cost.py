"""
LLM client with caching and cost tracking.

Supports OpenAI-compatible APIs (GPT, DeepSeek, local vLLM/Ollama, etc.)
Uses SQLite for persistent caching of API responses.
"""

import os
import json
import time
import hashlib
import sqlite3
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field


@dataclass
class CostRecord:
    """Record of a single LLM API call cost."""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False


@dataclass
class CostSummary:
    """Aggregated cost across multiple calls."""
    total_calls: int = 0
    cache_hits: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    records: List[CostRecord] = field(default_factory=list)

    def add(self, record: CostRecord):
        self.total_calls += 1
        if record.cache_hit:
            self.cache_hits += 1
        self.total_prompt_tokens += record.prompt_tokens
        self.total_completion_tokens += record.completion_tokens
        self.total_tokens += record.total_tokens
        self.total_cost_usd += record.estimated_cost_usd
        self.total_latency_ms += record.latency_ms
        self.records.append(record)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": self.cache_hits / self.total_calls if self.total_calls else 0,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_latency_s": round(self.total_latency_ms / 1000, 2),
            "avg_latency_ms": round(self.total_latency_ms / self.total_calls, 1) if self.total_calls else 0,
            "avg_tokens_per_call": round(self.total_tokens / self.total_calls, 1) if self.total_calls else 0,
        }


# ─── Pricing (USD per 1M tokens) ────────────────────────────

MODEL_PRICING = {
    "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
    "gpt-4o": {"prompt": 2.50, "completion": 10.00},
    "deepseek-chat": {"prompt": 0.14, "completion": 0.28},
    "deepseek-reasoner": {"prompt": 0.55, "completion": 2.19},
    "qwen2.5-1.5b-instruct": {"prompt": 0.0, "completion": 0.0},  # local = free
    "qwen2.5-7b-instruct": {"prompt": 0.0, "completion": 0.0},
    "qwen3.5:0.8b": {"prompt": 0.0, "completion": 0.0},
    "qwen3.5:2b": {"prompt": 0.0, "completion": 0.0},
    "qwen3.5:4b": {"prompt": 0.0, "completion": 0.0},
    "qwen3.5:9b": {"prompt": 0.0, "completion": 0.0},
    "qwen3.5:27b": {"prompt": 0.0, "completion": 0.0},
    "qwen3.5:35b": {"prompt": 0.0, "completion": 0.0},
    "glm-4.7-flash:latest": {"prompt": 0.0, "completion": 0.0},
    "gemma4:26b": {"prompt": 0.0, "completion": 0.0},
    "gemma4:31b": {"prompt": 0.0, "completion": 0.0},
    "gpt-oss:latest": {"prompt": 0.0, "completion": 0.0},
    "default": {"prompt": 0.15, "completion": 0.60},
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a single API call."""
    pricing = MODEL_PRICING.get(model, MODEL_PRICING["default"])
    cost = (
        prompt_tokens / 1_000_000 * pricing["prompt"]
        + completion_tokens / 1_000_000 * pricing["completion"]
    )
    return cost


# ─── Token counting ───────────────────────────────────────────

def count_tokens_approx(text: str) -> int:
    """
    Approximate token count (fallback when tiktoken not available).
    Rough estimate: ~4 chars per token for English text.
    """
    return max(1, len(text) // 4)


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count tokens using tiktoken if available, otherwise approximate."""
    try:
        import tiktoken
        # Map model to encoding
        if "gpt-4" in model or "gpt-3" in model:
            enc = tiktoken.encoding_for_model(model)
        else:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except (ImportError, Exception):
        return count_tokens_approx(text)


# ─── Client ──────────────────────────────────────────────────

class LLMClient:
    """OpenAI-compatible LLM client with caching."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        request_timeout: Optional[float] = None,
        cache_dir: Optional[str] = None,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", None)
        self.temperature = temperature
        self.max_tokens = max_tokens
        if request_timeout is None:
            request_timeout = float(os.environ.get("LLM_REQUEST_TIMEOUT", "600"))
        self.request_timeout = request_timeout
        self.ollama_native = os.environ.get("OLLAMA_NATIVE", "").lower() in {
            "1", "true", "yes", "on"
        }

        # Cache setup
        if cache_dir is None:
            cache_dir = os.path.join(
                os.path.dirname(__file__), "..", "..", "outputs", "cache"
            )
        self.cache_path = os.path.join(cache_dir, "llm_cache.db")
        os.makedirs(cache_dir, exist_ok=True)
        self._init_cache()

        self.cost_summary = CostSummary()

    def _init_cache(self):
        """Initialize SQLite cache."""
        conn = sqlite3.connect(self.cache_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                model TEXT,
                system_prompt TEXT,
                user_prompt TEXT,
                response TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                latency_ms REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()

    def _cache_key(self, system_prompt: str, user_prompt: str) -> str:
        """Generate deterministic cache key."""
        backend = "ollama_native" if self.ollama_native else "openai_compatible"
        content = f"{backend}|{self.model}|{self.temperature}|{system_prompt}|{user_prompt}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _ollama_api_base(self) -> str:
        """Return Ollama native API base URL."""
        if self.base_url:
            return self.base_url.rstrip("/").removesuffix("/v1")
        return os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")

    def _cache_get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve from cache."""
        conn = sqlite3.connect(self.cache_path)
        row = conn.execute(
            "SELECT response, prompt_tokens, completion_tokens, latency_ms FROM llm_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        conn.close()
        if row:
            return {
                "response": row[0],
                "prompt_tokens": row[1],
                "completion_tokens": row[2],
                "latency_ms": row[3],
            }
        return None

    def _cache_set(self, cache_key: str, system_prompt: str, user_prompt: str,
                   response: str, prompt_tokens: int, completion_tokens: int, latency_ms: float):
        """Store in cache."""
        conn = sqlite3.connect(self.cache_path)
        conn.execute(
            "INSERT OR REPLACE INTO llm_cache "
            "(cache_key, model, system_prompt, user_prompt, response, "
            "prompt_tokens, completion_tokens, latency_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (cache_key, self.model, system_prompt, user_prompt, response,
             prompt_tokens, completion_tokens, latency_ms),
        )
        conn.commit()
        conn.close()

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        use_cache: bool = True,
    ) -> Tuple[str, CostRecord]:
        """
        Send a chat completion request. Returns (response_text, cost_record).
        
        Args:
            system_prompt: System message content.
            user_prompt: User message content.
            use_cache: Whether to check/update cache (default True).
        
        Returns:
            Tuple of (response_text, CostRecord).
        """
        cache_key = self._cache_key(system_prompt, user_prompt)

        # Check cache
        if use_cache:
            cached = self._cache_get(cache_key)
            if cached:
                record = CostRecord(
                    model=self.model,
                    prompt_tokens=cached["prompt_tokens"],
                    completion_tokens=cached["completion_tokens"],
                    total_tokens=cached["prompt_tokens"] + cached["completion_tokens"],
                    estimated_cost_usd=0.0,  # cached = no new cost
                    latency_ms=0.0,
                    cache_hit=True,
                )
                self.cost_summary.add(record)
                return cached["response"], record

        # Estimate tokens
        prompt_tokens = count_tokens(system_prompt + user_prompt, self.model)

        # Call API
        t0 = time.time()
        if self.ollama_native:
            try:
                payload = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "think": False,
                    "options": {
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens,
                    },
                }
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    f"{self._ollama_api_base()}/api/chat",
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                    response = json.loads(resp.read().decode("utf-8"))
                message = response.get("message", {})
                response_text = message.get("content") or ""
                completion_tokens = int(response.get("eval_count") or 0)
                actual_prompt_tokens = int(response.get("prompt_eval_count") or prompt_tokens)
            except urllib.error.URLError as e:
                raise RuntimeError(f"Ollama native call failed: {e}") from e
            except Exception as e:
                raise RuntimeError(f"Ollama native call failed: {e}") from e
        else:
            try:
                from openai import OpenAI
                client_kwargs = {"api_key": self.api_key}
                if self.base_url:
                    client_kwargs["base_url"] = self.base_url
                client = OpenAI(**client_kwargs)

                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                response_text = response.choices[0].message.content or ""
                completion_tokens = response.usage.completion_tokens if response.usage else 0
                actual_prompt_tokens = response.usage.prompt_tokens if response.usage else prompt_tokens

            except ImportError:
                raise RuntimeError(
                    "openai package not installed. Install with: pip install openai"
                )
            except Exception as e:
                raise RuntimeError(f"LLM API call failed: {e}")

        latency_ms = (time.time() - t0) * 1000

        # Record cost
        total_tokens = actual_prompt_tokens + completion_tokens
        cost = estimate_cost(self.model, actual_prompt_tokens, completion_tokens)

        record = CostRecord(
            model=self.model,
            prompt_tokens=actual_prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            latency_ms=latency_ms,
            cache_hit=False,
        )
        self.cost_summary.add(record)

        # Cache the result
        if use_cache:
            self._cache_set(
                cache_key, system_prompt, user_prompt, response_text,
                actual_prompt_tokens, completion_tokens, latency_ms,
            )

        return response_text, record

    def get_cost_summary(self) -> Dict[str, Any]:
        return self.cost_summary.to_dict()


# ─── Dual-Model Client ───────────────────────────────────────

class DualModelClient:
    """
    Wraps two LLMClient instances for Architecture C pipelines:
    - optimizer_model: larger model that generates critiques (27B)
    - evaluator_model: smaller/cheaper model that scores candidates (4B/3B)

    Cache keys include model name, so separate LLMClient instances
    with different model names naturally get separate caches.
    """

    def __init__(
        self,
        optimizer_model: str = "qwen3.5:27b",
        evaluator_model: str = "qwen3.5:4b",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        optimizer_temperature: float = 0.3,
        evaluator_temperature: float = 0.0,
        max_tokens: int = 256,
        request_timeout: Optional[float] = None,
        cache_dir: Optional[str] = None,
    ):
        """
        Args:
            optimizer_model: Model name for the optimizer (critique generation).
            evaluator_model: Model name for the evaluator (scoring candidates).
            api_key: API key passed through to both inner clients.
            base_url: Base URL passed through to both inner clients.
            optimizer_temperature: Temperature for optimizer calls (default 0.3).
            evaluator_temperature: Temperature for evaluator calls (default 0.0 = deterministic).
            max_tokens: Max tokens passed through to both inner clients.
            request_timeout: Per-request timeout in seconds for local/backend calls.
            cache_dir: Cache directory passed through to both inner clients.
        """
        self.optimizer_model = optimizer_model
        self.evaluator_model = evaluator_model

        self.optimizer = LLMClient(
            model=optimizer_model,
            api_key=api_key,
            base_url=base_url,
            temperature=optimizer_temperature,
            max_tokens=max_tokens,
            request_timeout=request_timeout,
            cache_dir=cache_dir,
        )
        self.evaluator = LLMClient(
            model=evaluator_model,
            api_key=api_key,
            base_url=base_url,
            temperature=evaluator_temperature,
            max_tokens=max_tokens,
            request_timeout=request_timeout,
            cache_dir=cache_dir,
        )

    def optimizer_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        use_cache: bool = True,
    ) -> Tuple[str, CostRecord]:
        """Delegate to the optimizer LLMClient. Returns (response_text, cost_record)."""
        return self.optimizer.chat(system_prompt, user_prompt, use_cache=use_cache)

    def evaluator_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        use_cache: bool = True,
    ) -> Tuple[str, CostRecord]:
        """Delegate to the evaluator LLMClient. Returns (response_text, cost_record)."""
        return self.evaluator.chat(system_prompt, user_prompt, use_cache=use_cache)

    def get_cost_summary(self) -> Dict[str, Any]:
        """Return combined cost summary for both inner clients."""
        optimizer_summary = self.optimizer.get_cost_summary()
        evaluator_summary = self.evaluator.get_cost_summary()

        combined_calls = optimizer_summary["total_calls"] + evaluator_summary["total_calls"]
        combined_cache_hits = optimizer_summary["cache_hits"] + evaluator_summary["cache_hits"]

        return {
            "optimizer_model": self.optimizer_model,
            "evaluator_model": self.evaluator_model,
            "total_calls": combined_calls,
            "cache_hits": combined_cache_hits,
            "cache_hit_rate": combined_cache_hits / combined_calls if combined_calls else 0,
            "total_prompt_tokens": (
                optimizer_summary["total_prompt_tokens"]
                + evaluator_summary["total_prompt_tokens"]
            ),
            "total_completion_tokens": (
                optimizer_summary["total_completion_tokens"]
                + evaluator_summary["total_completion_tokens"]
            ),
            "total_tokens": (
                optimizer_summary["total_tokens"] + evaluator_summary["total_tokens"]
            ),
            "total_cost_usd": round(
                optimizer_summary["total_cost_usd"] + evaluator_summary["total_cost_usd"], 6
            ),
            "total_latency_s": round(
                optimizer_summary["total_latency_s"] + evaluator_summary["total_latency_s"], 2
            ),
            "optimizer": optimizer_summary,
            "evaluator": evaluator_summary,
        }
