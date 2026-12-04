#!/usr/bin/env python
"""Controlled pilot, no LLM: when does the sheaf residual see what pairwise checks cannot?

Setting. Entities carry a hidden scalar (think: a year). Every report from a source
asserts a relative fact on an edge, "v is d after u", so the claim sheaf is the
constant sheaf R with observations y_e = x_v - x_u + noise. One source misreports
one edge by `delta`. Negatives have no misreport.

Conditions (how edges are reported)
  single       each edge is reported once: no two reports concern the same pair,
               so every pairwise check is blind (cycle-only conflicts)
  independent  each edge is reported by r independent sources (independent noise)
  copied       each edge is reported r times, but the copies descend from one source
               (same value, same error): raw capacity rises, independent capacity does not

Graph families
  triangles    random graph with many triangles (2-hop composition can see conflicts)
  girth4       3x4 grid: cycles exist but no triangles (bounded composition is blind)
  tree         random spanning tree: zero capacity (Prop. 4)

Methods
  pairwise     largest spread among reports on the same pair; localise the report
               farthest from that pair's median
  triangle     largest |cycle sum| over triangles of per-pair medians (what 2-hop path
               composition can check); localise the pair in most violated triangles
  sheaf        largest |residual| of the least-squares fit over all reports;
               localise the largest residual entry. `sheaf-gap` names an edge only
               when top1 - top2 > 2 * sigma * sqrt(2) (Prop. 6), otherwise abstains.

  python scripts/synthetic_pilot.py --trials 400 --out results/synthetic
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def make_graph(kind, rng, n=12):
    if kind == "girth4":
        R, C = 3, 4
        idx = lambda r, c: r * C + c
        E = [(idx(r, c), idx(r, c + 1)) for r in range(R) for c in range(C - 1)]
        E += [(idx(r, c), idx(r + 1, c)) for r in range(R - 1) for c in range(C)]
        return R * C, E
    if kind == "tree":
        return n, [(int(rng.integers(0, v)), v) for v in range(1, n)]
    # triangles: random spanning tree plus random chords, p chosen to give many triangles
    E = {(int(rng.integers(0, v)), v) for v in range(1, n)}
    for u, v in itertools.combinations(range(n), 2):
        if rng.random() < 0.25:
            E.add((u, v))
    return n, sorted(E)


def rank(D):
    return int(np.linalg.matrix_rank(D)) if D.size else 0


def trial(kind, cond, r, sigma, delta, positive, rng):
    n, E = make_graph(kind, rng)
    x = rng.integers(0, 40, size=n).astype(float)
    reps = []                       # (edge index, value, lineage id)
    lineage = 0
    for ei, (u, v) in enumerate(E):
        k = 1 if cond == "single" else r
        if cond == "copied":
            val = x[v] - x[u] + rng.normal(0, sigma)
            reps += [(ei, val, lineage)] * k
            lineage += 1
        else:
            for _ in range(k):
                reps.append((ei, x[v] - x[u] + rng.normal(0, sigma), lineage))
                lineage += 1
    bad_lineage = None
    if positive:
        bad_lineage = reps[int(rng.integers(0, len(reps)))][2]
        sign = 1.0 if rng.random() < 0.5 else -1.0
        reps = [(e, val + sign * delta if lin == bad_lineage else val, lin) for e, val, lin in reps]

    m = len(reps)
    D = np.zeros((m, n))
    y = np.array([val for _, val, _ in reps])
    for i, (ei, _, _) in enumerate(reps):
        u, v = E[ei]
        D[i, u], D[i, v] = -1.0, 1.0
    rk = rank(D)
    cap = m - rk
    # independent capacity: one row per lineage
    first = {}
    for i, (_, _, lin) in enumerate(reps):
        first.setdefault(lin, i)
    Dl = D[sorted(first.values())]
    cap_ind = len(first) - rank(Dl)

    out = {"cap": cap, "cap_ind": cap_ind}
    correct = lambda i: bad_lineage is not None and reps[i][2] == bad_lineage

    # sheaf
    xh, *_ = np.linalg.lstsq(D, y, rcond=None)
    res = np.abs(y - D @ xh)
    # copies of one lineage share a residual; rank lineages, not rows
    lin_res = defaultdict(float)
    for i, (_, _, lin) in enumerate(reps):
        lin_res[lin] = max(lin_res[lin], res[i])
    order = sorted(lin_res, key=lambda l: -lin_res[l])
    out["sheaf_score"] = float(res.max()) if m else 0.0
    out["sheaf_loc"] = float(bad_lineage is not None and order[0] == bad_lineage)
    gap = lin_res[order[0]] - (lin_res[order[1]] if len(order) > 1 else 0.0)
    named = gap > 2 * sigma * np.sqrt(2)
    out["sheaf_named"] = float(named)
    out["sheaf_named_correct"] = float(named and bad_lineage is not None and order[0] == bad_lineage)

    # pairwise
    by_edge = defaultdict(list)
    for i, (ei, val, _) in enumerate(reps):
        by_edge[ei].append(i)
    spread, best = 0.0, None
    med = {}
    for ei, idx in by_edge.items():
        vals = y[idx]
        med[ei] = float(np.median(vals))
        s = float(vals.max() - vals.min())
        if s > spread:
            spread, best = s, ei
    out["pairwise_score"] = spread
    if best is not None and spread > 0:
        idx = by_edge[best]
        far = max(idx, key=lambda i: (abs(y[i] - med[best]), rng.random()))
        out["pairwise_loc"] = float(correct(far))
    else:
        out["pairwise_loc"] = 0.0

    # triangle check on per-pair medians
    eid = {}
    for ei, (u, v) in enumerate(E):
        eid[(u, v)] = (ei, 1.0)
        eid[(v, u)] = (ei, -1.0)
    adj = defaultdict(set)
    for u, v in E:
        adj[u].add(v)
        adj[v].add(u)
    viol = defaultdict(float)
    tmax = 0.0
    for u, v in E:
        for w in adj[u] & adj[v]:
            if w <= max(u, v):
                continue
            s = 0.0
            for a, b in ((u, v), (v, w), (w, u)):
                ei, sg = eid[(a, b)]
                s += sg * med[ei]
            s = abs(s)
            tmax = max(tmax, s)
            for a, b in ((u, v), (v, w), (w, u)):
                viol[eid[(a, b)][0]] += s
    out["triangle_score"] = tmax
    if viol and tmax > 0:
        be = max(viol, key=lambda e: (viol[e], rng.random()))
        idx = by_edge[be]
        far = max(idx, key=lambda i: (abs(y[i] - med[be]), rng.random()))
        out["triangle_loc"] = float(correct(far))
    else:
        out["triangle_loc"] = 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--r", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--delta", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/synthetic")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    table = {}
    for kind in ("triangles", "girth4", "tree"):
        for cond in ("single", "independent", "copied"):
            pos = [trial(kind, cond, a.r, a.sigma, a.delta, True, rng) for _ in range(a.trials)]
            neg = [trial(kind, cond, a.r, a.sigma, a.delta, False, rng) for _ in range(a.trials)]
            row = {"cap": round(np.mean([p["cap"] for p in pos]), 2),
                   "cap_ind": round(np.mean([p["cap_ind"] for p in pos]), 2)}
            for m in ("pairwise", "triangle", "sheaf"):
                row[f"{m}_auroc"] = round(auroc([p[f"{m}_score"] for p in pos], [q[f"{m}_score"] for q in neg]), 3)
                row[f"{m}_loc"] = round(float(np.mean([p[f"{m}_loc"] for p in pos])), 3)
            named = [p for p in pos if p["sheaf_named"]]
            row["sheaf_gap_named_rate"] = round(len(named) / len(pos), 3)
            row["sheaf_gap_precision"] = round(float(np.mean([p["sheaf_named_correct"] for p in named])), 3) if named else None
            row["sheaf_gap_false_naming_on_negatives"] = round(float(np.mean([q["sheaf_named"] for q in neg])), 3)
            table[f"{kind}/{cond}"] = row
            print(f"{kind:9s} {cond:11s}", json.dumps(row))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "summary.json").write_text(
        json.dumps({"args": vars(a), "results": table}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
