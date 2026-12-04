"""Identification (AUROC) and localisation metrics."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

Triple = Tuple[str, str, str]


_NEG = {"not", "no", "never", "non", "isn't", "wasn't"}


def _tok(x: str) -> set:
    x = x.lower().replace("_", " ")
    for ch in "()[],.'\"’":
        x = x.replace(ch, " ")
    return set(x.split())


def _jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def triple_match(a: Sequence[str], b: Sequence[str], thr: float = 0.5) -> bool:
    """Slot-wise match: subject, relation and object must each overlap (token
    Jaccard >= thr), and negation must agree, so 'brother' != 'father' and
    'equivalent to' != 'not equivalent to'."""
    (sa, ra, oa), (sb, rb, ob) = [tuple(map(_tok, t)) for t in (a, b)]
    if bool(ra & _NEG) != bool(rb & _NEG):
        return False
    return _jac(sa, sb) >= thr and _jac(ra, rb) >= thr and _jac(oa, ob) >= thr


def localisation(pred: Iterable[Triple], conflicts: Sequence[Sequence[Triple]]) -> Dict[str, float]:
    """conflicts: one list of gold (perturbed) triples per conflict. A conflict is
    found when any of its triples is predicted (for multi-hop, any path edge).
    loc_all = every conflict found (MAGIC's LOC); loc_any = at least one found;
    precision = share of predicted triples that are gold; n_pred for context."""
    pred = list(pred)
    conflicts = [list(u) for u in conflicts if u]
    if not conflicts:
        return {"loc_all": float("nan"), "loc_any": float("nan"),
                "precision": float("nan"), "n_pred": len(pred)}
    found = [any(triple_match(p, g) for p in pred for g in unit) for unit in conflicts]
    gold = [g for unit in conflicts for g in unit]
    prec = (sum(any(triple_match(p, g) for g in gold) for p in pred) / len(pred)) if pred else 0.0
    return {"loc_all": float(all(found)), "loc_any": float(any(found)),
            "recall": sum(found) / len(found), "precision": prec, "n_pred": len(pred)}


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(scores, dtype=float)))


def bootstrap_ci(scores, labels, n: int = 2000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(labels), len(labels))
        if len(set(labels[idx].tolist())) < 2:
            continue
        vals.append(auroc(scores[idx], labels[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
