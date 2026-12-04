"""Score one pair of contexts with every method."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .baselines import direct_llm_score, max_contradiction, triad_imbalance
from .claims import Claim, Relation, build_signed_claim_sheaf, candidate_pairs, norm, two_hop_paths

Triple = Tuple[str, str, str]


def to_claims(triples: Sequence[Triple], source: str) -> List[Claim]:
    seen, out = set(), []
    for i, (s, r, o) in enumerate(triples):
        key = (norm(s), norm(r), norm(o))
        if key in seen:
            continue
        seen.add(key)
        out.append(Claim(f"{source}:{i}", s, r, o, source))
    return out


def score_pair(
    llm,
    ctx1: str,
    ctx2: str,
    triples1: Optional[Sequence[Triple]] = None,
    triples2: Optional[Sequence[Triple]] = None,
    multihop: bool = True,
    loc_threshold: float = 0.1,
    run_direct: bool = True,
) -> Dict:
    """triples1/2 given -> oracle extraction; otherwise the LLM extracts them."""
    if triples1 is None:
        triples1 = llm.extract_triples(ctx1)
    if triples2 is None:
        triples2 = llm.extract_triples(ctx2)
    claims = to_claims(triples1, "ctx1") + to_claims(triples2, "ctx2")
    if multihop:
        claims += two_hop_paths(claims)
    pairs = candidate_pairs(claims)
    relations: List[Relation] = llm.judge_pairs(pairs) if pairs else []

    S = build_signed_claim_sheaf(claims, relations)
    _, _, inc, per_edge = S.residual()
    by_id = {c.cid: c for c in claims}

    # localisation: ctx2 claims on contradiction edges with residual above threshold
    predicted: List[Claim] = []
    ranked = sorted(
        [(per_edge[i], e) for i, e in enumerate(S.edges) if e.label == "contradict"],
        key=lambda t: t[0], reverse=True,
    )
    for res, e in ranked:
        if res < loc_threshold:
            break
        for cid in (e.meta.get("a"), e.meta.get("b")):
            c = by_id.get(cid)
            if c is None or c.source != "ctx2":
                continue
            if c.parts:
                predicted.extend(by_id[p] for p in c.parts)
            else:
                predicted.append(c)

    out = {
        "n_claims": len([c for c in claims if not c.parts]),
        "n_paths": len([c for c in claims if c.parts]),
        "n_pairs": len(pairs),
        "n_contradict": sum(r.kind == "contradict" for r in relations),
        "capacity": S.capacity(),
        "euler_char": S.euler_characteristic(),
        "score_sheaf_inc": inc,
        "score_sheaf_frustration": S.frustration(),
        "score_max_contradiction": max_contradiction(relations),
        "score_triad_imbalance": triad_imbalance(claims, relations),
        "pred_sheaf": sorted({(c.subject, c.relation, c.obj) for c in predicted}),
    }
    if run_direct:
        d = llm.direct_detect(ctx1, ctx2)
        out["score_direct_llm"] = direct_llm_score(d)
        out["pred_direct_llm"] = [tuple(map(str, t[:3])) for t in d.get("conflicts", [])
                                  if isinstance(t, (list, tuple)) and len(t) >= 3]
    return out
