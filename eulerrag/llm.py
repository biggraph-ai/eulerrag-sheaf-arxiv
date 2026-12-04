"""Thin OpenAI wrapper with an on-disk cache.

The API key is read from the OPENAI_API_KEY environment variable by the OpenAI
SDK. It is never written to disk or logs. Every response is cached in a JSONL
file keyed by a hash of (model, prompt), so reruns cost nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .claims import Claim, Relation

SYSTEM = "You are a careful information-extraction and verification assistant. Reply with JSON only."


class LLM:
    def __init__(self, model: str = "gpt-4o-mini", cache_path: str = ".cache/llm.jsonl",
                 temperature: float = 0.0, max_retries: int = 4):
        self.model = model
        # reasoning models (o-series, gpt-5 family) reject a temperature setting
        self.reasoning = model.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))
        self.temperature = temperature
        self.max_retries = max_retries
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, dict] = {}
        if self.cache_path.exists():
            with self.cache_path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        self._cache[rec["key"]] = rec["value"]
                    except Exception:
                        continue
        self._client = None
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _client_lazy(self):
        if self._client is None:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("Set OPENAI_API_KEY in your environment (never in code).")
            from openai import OpenAI  # imported lazily so tests run without the SDK
            self._client = OpenAI()
        return self._client

    def json(self, prompt: str) -> dict:
        key = hashlib.sha256(f"{self.model}\n{self.temperature}\n{prompt}".encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        client = self._client_lazy()
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                kw = {} if self.reasoning else {"temperature": self.temperature}
                resp = client.chat.completions.create(
                    model=self.model,
                    **kw,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": prompt}],
                )
                self.calls += 1
                if resp.usage:
                    self.prompt_tokens += resp.usage.prompt_tokens
                    self.completion_tokens += resp.usage.completion_tokens
                value = json.loads(resp.choices[0].message.content or "{}")
                break
            except Exception as exc:  # rate limits, transient errors, bad JSON
                msg = str(exc).lower()
                if "temperature" in msg and not self.reasoning:   # model refuses temperature: retry without
                    self.reasoning = True
                    continue
                if getattr(exc, "status_code", None) in (401, 403, 404):  # bad key or unknown/retired model
                    raise
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay *= 2
        self._cache[key] = value
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}) + "\n")
        return value

    # ------------------------------------------------------------ tasks
    def extract_triples(self, text: str) -> List[Tuple[str, str, str]]:
        prompt = (
            "Extract every factual statement in the passage as a (subject, relation, object) triple. "
            "Keep negations and directions explicit in the relation (e.g. 'is different from', "
            "'is followed by', 'is not part of'). Use entity names exactly as written.\n"
            'Return {"triples": [["subject", "relation", "object"], ...]}.\n\n'
            f"Passage:\n{text}"
        )
        out = self.json(prompt).get("triples", [])
        return [tuple(map(str, t[:3])) for t in out if isinstance(t, (list, tuple)) and len(t) >= 3]

    def judge_pairs(self, pairs: List[Tuple[Claim, Claim]], batch: int = 40) -> List[Relation]:
        rels: List[Relation] = []
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            lines = "\n".join(
                f"{k}. A: {a.text}\n   B: {b.text}" for k, (a, b) in enumerate(chunk)
            )
            prompt = (
                "For each numbered pair, decide whether statement B is consistent with statement A.\n"
                "- support: B restates or is implied by A\n"
                "- contradict: A and B cannot both be true (e.g. same vs. different, merged vs. "
                "separated, reversed order, a single-valued attribute with different values)\n"
                "- neutral: compatible, or about different things\n"
                "Treat ' -> ' inside a statement as a chain of relations that must all hold.\n"
                'Return {"judgments": [{"id": k, "label": "support|contradict|neutral", '
                '"confidence": 0.0-1.0}, ...]} with one entry per pair.\n\n' + lines
            )
            out = self.json(prompt).get("judgments", [])
            for j in out:
                try:
                    k = int(j["id"])
                    a, b = chunk[k]
                except Exception:
                    continue
                label = str(j.get("label", "neutral")).lower()
                if label not in ("support", "contradict", "neutral"):
                    label = "neutral"
                conf = float(j.get("confidence", 1.0) or 0.0)
                rels.append(Relation(a.cid, b.cid, label, max(0.0, min(1.0, conf))))
        return rels

    def paraphrase(self, text: str) -> str:
        prompt = (
            "Rewrite the passage with different wording and sentence order. Keep every fact, "
            "every negation and every direction exactly the same; add nothing.\n"
            'Return {"text": "..."}.\n\n' + text
        )
        return str(self.json(prompt).get("text", ""))

    def direct_detect(self, ctx1: str, ctx2: str) -> dict:
        prompt = (
            "Compare Context 1 and Context 2. Think step by step about each fact, then decide "
            "whether they contain any factual conflict. If they do, list each conflicting "
            "statement from Context 2 as a (subject, relation, object) triple.\n"
            'Return {"conflict": true|false, "confidence": 0.0-1.0, '
            '"conflicts": [["subject", "relation", "object"], ...]}.\n\n'
            f"Context 1:\n{ctx1}\n\nContext 2:\n{ctx2}"
        )
        return self.json(prompt)
