"""Conflict-detection baselines sharing the same verifier judgments."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Tuple

from .claims import Claim, Relation, entities


def max_contradiction(relations: List[Relation]) -> float:
    """Highest verifier confidence on any contradiction edge (0 if none)."""
    return max((r.confidence for r in relations if r.kind == "contradict"), default=0.0)


def triad_imbalance(claims: List[Claim], relations: List[Relation]) -> float:
    """SIGMA-style signed triad balance (Heider 1946; Zaslavsky 1982).

    Decisive relations are the verifier's support/contradict labels plus
    within-source support between claims that share an entity (a source is
    taken to be self-consistent). Returns the fraction of decisive triads whose
    sign product is negative.
    """
    sign: Dict[Tuple[str, str], int] = {}

    def put(a: str, b: str, s: int) -> None:
        key = (a, b) if a < b else (b, a)
        sign[key] = s

    base = [c for c in claims if not c.parts]
    for c1, c2 in combinations(base, 2):
        if c1.source == c2.source and entities(c1) & entities(c2):
            put(c1.cid, c2.cid, +1)
    for r in relations:
        if r.kind == "support":
            put(r.a, r.b, +1)
        elif r.kind == "contradict":
            put(r.a, r.b, -1)
    nbrs: Dict[str, set] = {}
    for a, b in sign:
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    total = bad = 0
    for (a, b), s_ab in sign.items():
        for c in nbrs.get(a, set()) & nbrs.get(b, set()):
            if c <= b:  # count each triangle once (a < b < c)
                continue
            s_ac = sign[(a, c) if a < c else (c, a)]
            s_bc = sign[(b, c) if b < c else (c, b)]
            total += 1
            bad += int(s_ab * s_ac * s_bc < 0)
    return bad / total if total else 0.0


def direct_llm_score(out: dict) -> float:
    conf = float(out.get("confidence", 0.5) or 0.5)
    return conf if bool(out.get("conflict", False)) else 1.0 - conf
