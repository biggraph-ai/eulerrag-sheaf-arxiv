#!/usr/bin/env python
"""Re-analyse a finished pilot from the LLM cache alone (no API calls).

For every positive example it rebuilds the claims, the verifier's judgements and
the sheaf. It then ranks context-2 claims by several scores and compares them at
equal budget, k = number of gold conflicts:
  sheaf     largest sheaf residual on an incident contradiction edge (the pilot's rule)
  verifier  largest verifier confidence on an incident contradiction edge (no sheaf)
  count     number of incident contradiction edges
  diff      claim has no matching claim in context 1 (no verifier at all)
It also reports mean average precision over all context-2 claims, so no threshold is needed.

  python scripts/analyze_offline.py --data-dir MAGIC --rows results/llm/rows.jsonl --mode llm
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eulerrag.claims import build_signed_claim_sheaf, candidate_pairs, two_hop_paths  # noqa: E402
from eulerrag.llm import LLM  # noqa: E402
from eulerrag.magic import load_magic  # noqa: E402
from eulerrag.metrics import triple_match  # noqa: E402
from eulerrag.pipeline import to_claims  # noqa: E402


class CacheOnly(LLM):
    misses = 0

    def _client_lazy(self):
        CacheOnly.misses += 1
        raise KeyError("not in cache")

    def json(self, prompt):
        try:
            return super().json(prompt)
        except KeyError:
            return {}


def oracle_triples(ex):
    return list(ex.subgraph) + list(ex.original), list(ex.subgraph) + ex.perturbed


def avg_precision(scores, rel):
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    hits, ap = 0, 0.0
    for rank, i in enumerate(order, 1):
        if rel[i]:
            hits += 1
            ap += hits / rank
    return ap / max(sum(rel), 1)


def analyse(ex, llm, mode, multihop=True):
    if mode == "oracle":
        t1, t2 = oracle_triples(ex)
    else:
        t1, t2 = llm.extract_triples(ex.context1), llm.extract_triples(ex.context2)
    claims = to_claims(t1, "ctx1") + to_claims(t2, "ctx2")
    if multihop:
        claims += two_hop_paths(claims)
    pairs = candidate_pairs(claims)
    rels = llm.judge_pairs(pairs) if pairs else []
    S = build_signed_claim_sheaf(claims, rels)
    _, _, _, per_edge = S.residual()
    by_id = {c.cid: c for c in claims}
    conf = {(r.a, r.b): r.confidence for r in rels if r.kind == "contradict"}

    base2 = [c for c in claims if c.source == "ctx2" and not c.parts]
    base1 = [c for c in claims if c.source == "ctx1" and not c.parts]
    idx = {c.cid: i for i, c in enumerate(base2)}
    sheaf, verif, count = (np.zeros(len(base2)) for _ in range(3))
    for res, e in zip(per_edge, S.edges):
        if e.label != "contradict":
            continue
        a, b = e.meta["a"], e.meta["b"]
        cf = conf.get((a, b), conf.get((b, a), 0.0))
        for cid in (a, b):
            c = by_id.get(cid)
            if c is None or c.source != "ctx2":
                continue
            for p in (c.parts or (c.cid,)):
                if p in idx:
                    i = idx[p]
                    sheaf[i] = max(sheaf[i], res)
                    verif[i] = max(verif[i], cf)
                    count[i] += 1
    diff = np.array([0.0 if any(triple_match((c.subject, c.relation, c.obj), (d.subject, d.relation, d.obj)) for d in base1) else 1.0
                     for c in base2])
    gold_of = [[ui for ui, unit in enumerate(ex.conflicts) if any(triple_match((c.subject, c.relation, c.obj), g) for g in unit)]
               for c in base2]
    rel = [bool(g) for g in gold_of]
    k = len(ex.conflicts)
    out = {"n_ctx2": len(base2), "n_gold_claims": sum(rel), "k": k,
           "extraction_has_gold": float(sum(rel) > 0)}
    rng = np.random.default_rng(0)
    tieb = rng.random(len(base2)) * 1e-9          # random tie-break, same for every method
    for name, sc in (("sheaf", sheaf), ("verifier", verif), ("count", count), ("diff", diff)):
        s = sc + tieb
        top = np.argsort(-s)[:k] if len(s) else []
        top = [i for i in top if sc[i] > 0]       # a method may abstain (score 0)
        found = {u for i in top for u in gold_of[i]}
        out[f"{name}_recall@k"] = len(found) / k
        out[f"{name}_locall@k"] = float(len(found) == k)
        out[f"{name}_prec@k"] = (sum(rel[i] for i in top) / len(top)) if top else 0.0
        out[f"{name}_ap"] = avg_precision(s, rel) if sum(rel) else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--mode", choices=["llm", "oracle"], required=True)
    ap.add_argument("--cache", default=".cache/llm.jsonl")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    exs = {e.uid: e for e in load_magic(args.data_dir)}
    uids = [json.loads(l)["uid"] for l in open(args.rows, encoding="utf-8")]
    uids = [u for u in uids if not u.endswith("-neg")]
    llm = CacheOnly(model=args.model, cache_path=args.cache)
    rows = [dict(uid=u, hop=exs[u].hop, n=exs[u].n_conflicts, **analyse(exs[u], llm, args.mode)) for u in uids]

    keys = [k for k in rows[0] if k not in ("uid", "hop", "n")]
    rng = np.random.default_rng(1)
    summary = {"n": len(rows), "cache_misses": CacheOnly.misses,
               "mean": {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}}
    # paired bootstrap: sheaf minus each alternative
    B = 5000
    idx = rng.integers(0, len(rows), size=(B, len(rows)))
    summary["sheaf_minus"] = {}
    for alt in ("verifier", "count", "diff"):
        for m in ("recall@k", "ap"):
            d = np.array([r[f"sheaf_{m}"] - r[f"{alt}_{m}"] for r in rows])
            boots = d[idx].mean(axis=1)
            summary["sheaf_minus"][f"{alt}_{m}"] = {
                "mean": round(float(d.mean()), 4),
                "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}
    by = defaultdict(list)
    for r in rows:
        by[r["hop"]].append(r)
    summary["by_hop"] = {h: {k: round(float(np.mean([r[k] for r in rs])), 4)
                             for k in keys if k.endswith(("recall@k", "_ap"))} for h, rs in by.items()}
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
