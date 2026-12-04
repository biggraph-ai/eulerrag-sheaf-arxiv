"""Loader for the MAGIC benchmark (Lee, Lee and Kim, Findings of EMNLP 2025).

Data: https://github.com/HYU-NLP/MAGIC (CC-BY-4.0). Expected layout:
  <data_dir>/single-hop/{1..4}-single-hop_conflict.json
  <data_dir>/multi-hop/{1..4}-multi-hop_conflict.json
Each record has id, rel_id, subgraph, original_triplet, perturb_triplet,
context1, context2. Triples are strings "(subject | relation | object)" whose
names may themselves contain parentheses and commas.

How MAGIC builds a pair (checked against the data):
  context1 = verbalised subgraph + original triple(s)
  context2 = verbalised subgraph + perturbed triple(s)
original_triplet is a string (1 conflict) or a list (n conflicts).
perturb_triplet is a list of strings (1 conflict; for multi-hop the strings form
one path) or a list of lists (one list per conflict).
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Tuple

Triple = Tuple[str, str, str]


@dataclass
class MagicExample:
    uid: str
    hop: str                  # "single" | "multi"
    n_conflicts: int
    subgraph: List[Triple]
    original: List[Triple]
    conflicts: List[List[Triple]]   # gold: one list of perturbed triples per conflict
    context1: str
    context2: str

    @property
    def perturbed(self) -> List[Triple]:
        return [t for unit in self.conflicts for t in unit]


def _as_triple(x) -> Triple | None:
    if isinstance(x, dict):
        keys = [k.lower() for k in x]
        vals = {k.lower(): v for k, v in x.items()}
        for s, r, o in (("subject", "relation", "object"), ("head", "relation", "tail"),
                        ("s", "p", "o"), ("head", "rel", "tail")):
            if s in keys and r in keys and o in keys:
                return (str(vals[s]), str(vals[r]), str(vals[o]))
        if len(x) == 3:
            return tuple(str(v) for v in x.values())  # type: ignore
        return None
    if (isinstance(x, (list, tuple)) and len(x) == 3
            and all(not isinstance(v, (list, tuple, dict)) for v in x)
            and not any(isinstance(v, str) and " | " in v for v in x)):  # 3 MAGIC strings != 1 triple
        return (str(x[0]), str(x[1]), str(x[2]))
    if isinstance(x, str):
        s = x.strip()
        if " | " in s:                                  # MAGIC: "(s | r | o)"
            if s.startswith("(") and s.endswith(")"):
                s = s[1:-1]
            parts = [p.strip() for p in s.split(" | ")]
            if len(parts) == 3:
                return (parts[0], parts[1], parts[2])
            return None
        try:
            return _as_triple(ast.literal_eval(s))
        except Exception:
            parts = [p.strip(" []'\"") for p in re.split(r"\s*[,\t]\s*", s)]
            if len(parts) == 3:
                return (parts[0], parts[1], parts[2])
    return None


def parse_triples(x) -> List[Triple]:
    if x is None:
        return []
    if isinstance(x, str) and " | " in x:
        t = _as_triple(x)
        return [t] if t else []
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except Exception:
            try:
                x = ast.literal_eval(x)
            except Exception:
                t = _as_triple(x)
                return [t] if t else []
    t = _as_triple(x)
    if t:
        return [t]
    out: List[Triple] = []
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple)):
        for item in x:
            out.extend(parse_triples(item))
    return out


def parse_conflicts(perturb) -> List[List[Triple]]:
    """List of str -> one conflict (a single triple or a multi-hop path);
    list of lists -> one conflict per inner list."""
    if perturb is None:
        return []
    if isinstance(perturb, str):
        perturb = [perturb]
    if perturb and all(isinstance(u, list) for u in perturb):
        return [u for u in (parse_triples(u) for u in perturb) if u]
    unit = parse_triples(perturb)
    return [unit] if unit else []


def load_magic(data_dir: str) -> Iterator[MagicExample]:
    root = Path(data_dir)
    files = sorted(root.rglob("*-hop_conflict.json"))
    if not files:
        raise FileNotFoundError(f"No MAGIC files under {root}. Clone https://github.com/HYU-NLP/MAGIC")
    for f in files:
        m = re.match(r"(\d+)-(single|multi)-hop_conflict\.json", f.name)
        n, hop = (int(m.group(1)), m.group(2)) if m else (0, "unknown")
        data = json.loads(f.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            data = data.get("data", list(data.values()))
        for i, rec in enumerate(data):
            yield MagicExample(
                uid=f"{f.stem}-{rec.get('id', rec.get('ID', i))}",
                hop=hop,
                n_conflicts=n,
                subgraph=parse_triples(rec.get("subgraph")),
                original=parse_triples(rec.get("original_triplet")),
                conflicts=parse_conflicts(rec.get("perturb_triplet")),
                context1=str(rec.get("context1", "")),
                context2=str(rec.get("context2", "")),
            )
