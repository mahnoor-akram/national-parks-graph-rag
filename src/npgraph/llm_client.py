"""Groq chat client: disk cache, token-bucket throttle, retries, request ledger, usage log.

Self-contained (standard library and requests) so each repository can carry its own copy.
"""
import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

URL = "https://api.groq.com/openai/v1/chat/completions"
log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    """The local request budget, or the provider's long-window quota, is used up."""


class LLMError(RuntimeError):
    """failed_generation holds the model's text when the provider rejected it as invalid JSON."""

    def __init__(self, message, failed_generation=None):
        super().__init__(message)
        self.failed_generation = failed_generation


def cache_key(model, messages, params):
    blob = json.dumps({"model": model, "messages": messages, "params": params}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def redact(headers):
    return {k: "[REDACTED]" if k.lower() == "authorization" else v for k, v in headers.items()}


def parse_duration(value):
    """Parse '14m24s', '727ms', '2.1s' or a bare number of seconds."""
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        units = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 0.001}
        return sum(float(n) * units[u] for n, u in re.findall(r"([\d.]+)(ms|[dhms])", value))


class TokenBucket:
    """Groq reserves prompt tokens plus max_tokens when a request starts, so we do the same."""

    def __init__(self, per_minute, clock=time.monotonic, sleep=time.sleep):
        self.capacity, self.level, self.rate = per_minute, float(per_minute), per_minute / 60
        self.clock, self.sleep, self.at = clock, sleep, clock()

    def _refill(self):
        now = self.clock()
        self.level, self.at = min(self.capacity, self.level + (now - self.at) * self.rate), now

    def take(self, tokens):
        if tokens > self.capacity:
            raise LLMError(f"Request needs {tokens} tokens; the per-minute limit is {self.capacity}")
        self._refill()
        if self.level < tokens:
            self.sleep((tokens - self.level) / self.rate + 0.25)
            self._refill()
        self.level -= tokens

    def sync(self, headers):
        limit, left = headers.get("x-ratelimit-limit-tokens"), headers.get("x-ratelimit-remaining-tokens")
        if limit and left:
            self._refill()
            self.capacity, self.rate = int(limit), int(limit) / 60
            self.level = min(self.level, float(left)) if self.level < self.capacity else float(left)


class GroqClient:
    def __init__(self, cache_dir, daily_budget=90, tokens_per_minute=8000, max_retries=5, max_wait=120,
                 refill_s=864, wait_for_budget=False, output_tpm=None, session=None, sleep=time.sleep, now=time.time):
        self.dir = Path(cache_dir)
        (self.dir / "llm").mkdir(parents=True, exist_ok=True)
        # Quotas belong to the account, so several projects may point at one ledger.
        self.ledger_path = Path(os.getenv("LLM_LEDGER_PATH") or self.dir / "ledger.json")
        self.budget, self.tpm, self.max_retries, self.max_wait = daily_budget, tokens_per_minute, max_retries, max_wait
        self.refill_s, self.now, self.wait_for_budget = refill_s, now, wait_for_budget
        self.output_tpm, self.output_buckets = output_tpm or {}, {}
        self.waited_s = 0.0  # time spent waiting for rate limits, so callers can exclude it from latency
        self.session, self.sleep, self.buckets = session or requests.Session(), self._timed(sleep), {}

    def _timed(self, sleep):
        def wrapped(seconds):
            self.waited_s += seconds
            sleep(seconds)
        return wrapped

    def _ledger(self):
        return json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else {}

    def requests_used(self, model):
        """Requests not yet refilled. Groq returns them gradually (100 a day is one every 864 s), not at midnight."""
        row = self._ledger().get(model, {"used": 0, "at": 0})
        return max(0.0, row["used"] - (self.now() - row["at"]) / self.refill_s)

    def _check_budget(self, model):
        used = self.requests_used(model)
        if used + 1 > self.budget and self.wait_for_budget:
            wait = (used + 1 - self.budget) * self.refill_s + 1
            log.info("Budget reached for %s; waiting %.0f s for one request to return", model, wait)
            self.sleep(wait)
            used = self.requests_used(model)
        if used + 1 > self.budget:
            raise BudgetExceeded(f"Request budget of {self.budget} reached for {model}; one returns every {self.refill_s:.0f} s")

    def _count(self, model):
        used = self.requests_used(model)
        data = self._ledger()
        data[model] = {"used": round(used + 1, 3), "at": self.now(), "total": data.get(model, {}).get("total", 0) + 1}
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.ledger_path)

    def is_cached(self, model, messages, **params):
        return (self.dir / "llm" / f"{cache_key(model, messages, params)}.json").exists()

    def chat(self, model, messages, **params):
        """Return {content, finish_reason, usage, latency_s, cached}. Identical calls come from disk."""
        path = self.dir / "llm" / f"{cache_key(model, messages, params)}.json"
        if path.exists():
            return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        bucket = self.buckets.setdefault(model, TokenBucket(self.tpm, sleep=self.sleep))
        need = sum(len(m["content"]) for m in messages) // 3 + 80 + params.get("max_tokens", 1024)
        error = ""
        for attempt in range(self.max_retries + 1):
            bucket.take(need)
            if model in self.output_tpm:  # max_tokens is reserved against the output limit
                self.output_buckets.setdefault(model, TokenBucket(self.output_tpm[model], sleep=self.sleep)).take(params.get("max_tokens", 1024))
            self._check_budget(model)
            log.debug("POST %s headers=%s", model, redact(headers))
            start, wait = time.perf_counter(), None
            try:
                r = self.session.post(URL, headers=headers, json={"model": model, "messages": messages, **params}, timeout=120)
            except requests.RequestException as exc:
                error = type(exc).__name__
                if not isinstance(exc, requests.ConnectionError):  # a request that never left is not counted
                    self._count(model)
            else:
                self._count(model)
                latency = time.perf_counter() - start
                bucket.sync(r.headers)
                if r.status_code == 200:
                    body = r.json()
                    choice = body["choices"][0]
                    out = {"content": choice["message"].get("content") or "", "finish_reason": choice["finish_reason"],
                           "usage": body.get("usage", {}), "latency_s": round(latency, 3), "model": model}
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(path)
                    with (self.dir / "usage.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model,
                                            "latency_s": out["latency_s"], "attempts": attempt + 1, "usage": out["usage"]}) + "\n")
                    return {**out, "cached": False}
                error = f"HTTP {r.status_code}: {r.text[:300]}"
                if (r.status_code != 429 and r.status_code < 500) or "Request too large" in r.text:  # retrying cannot help
                    try:
                        partial = r.json()["error"].get("failed_generation")
                    except (ValueError, KeyError, TypeError, AttributeError):
                        partial = None
                    raise LLMError(error, partial)
                wait = parse_duration(r.headers.get("retry-after"))
                if wait and wait > self.max_wait:
                    raise BudgetExceeded(f"Provider asks to wait {wait:.0f} s. {error}")
            log.warning("Attempt %d for %s failed: %s", attempt + 1, model, error[:200])
            if attempt < self.max_retries:
                self.sleep(wait if wait is not None else min(2 ** attempt, 30))
        raise LLMError(f"Failed after {self.max_retries + 1} attempts: {error}")

    def chat_json(self, model, messages, **params):
        """JSON call (plain JSON mode unless response_format is given). Returns (parsed object, raw result)."""
        params.setdefault("response_format", {"type": "json_object"})
        result = self.chat(model, messages, **params)
        return json.loads(result["content"]), result
