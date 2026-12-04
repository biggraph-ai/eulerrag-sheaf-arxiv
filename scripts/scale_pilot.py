#!/usr/bin/env python
"""Scale pilot, no LLM: checking a knowledge graph larger than any reader's context.

A knowledge graph of relative-date facts (the relative-value sheaf, stalks R) is
built with 1,000 to 100,000 facts. One fact is wrong by `delta`. A user asks about
an entity q touched by that fact. Two ways to check the evidence:

  full    the sheaf residual over the WHOLE graph (one sparse solve, which can be
          done offline and reused by every query), read at the facts touching q
  slice   a retriever returns the B facts nearest q (breadth-first); the best any
          reader can do with that slice, a frontier LLM included, is to fit the
          slice exactly, which is the sheaf residual of the slice. So `slice` is
          an upper bound for every retrieve-then-read system with budget B.

A conflict is visible in the slice only if the slice contains a cycle through the
wrong fact ("checkable"). Graph families:
  grid      many short cycles (4-cycles): slices see conflicts easily
  ba        preferential attachment (hubs), like many real KGs
  regular3  random 3-regular: few short cycles, cycles grow with log(size)

Retrievers, at the same budget B:
  bfs     the B facts nearest q, breadth-first
  cycle   the facts touching q, then for each the shortest route that closes a cycle
          through it, then breadth-first fill (the idea of EulerRAG's expansion step)
  cycle2  as cycle, with a second closing route edge-disjoint from the first, so each fact
          about q lies on two independent cycles (one cycle detects; two can localise)

  python scripts/scale_pilot.py --out results/scale
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import diags
from scipy.sparse.linalg import cg, factorized


# ---------------------------------------------------------------- graphs
def largest_component(n, E):
    adj = [[] for _ in range(n)]
    for u, v in E:
        adj[u].append(v)
        adj[v].append(u)
    seen, best = [False] * n, []
    for s in range(n):
        if seen[s]:
            continue
        comp, dq = [], deque([s])
        seen[s] = True
        while dq:
            a = dq.popleft()
            comp.append(a)
            for b in adj[a]:
                if not seen[b]:
                    seen[b] = True
                    dq.append(b)
        if len(comp) > len(best):
            best = comp
    keep = {v: i for i, v in enumerate(sorted(best))}
    return len(keep), [(keep[u], keep[v]) for u, v in E if u in keep and v in keep]


def make_graph(kind, m, rng):
    """Return (n, edges) with about m edges, connected, no self-loops or duplicates."""
    if kind == "grid":
        C = int(np.sqrt(m / 2)) + 1
        R = max(2, int(round(m / (2 * C))))
        idx = lambda r, c: r * C + c
        E = [(idx(r, c), idx(r, c + 1)) for r in range(R) for c in range(C - 1)]
        E += [(idx(r, c), idx(r + 1, c)) for r in range(R - 1) for c in range(C)]
        return R * C, E
    if kind == "ba":
        k = 2
        n = m // k + k
        E, targets = set(), list(range(k))
        rep = []
        for v in range(k, n):
            chosen = set()
            while len(chosen) < k:
                chosen.add(rep[int(rng.integers(len(rep)))] if rep and rng.random() < 0.9 else int(rng.integers(v)))
            for u in chosen:
                E.add((min(u, v), max(u, v)))
                rep += [u, v]
        return largest_component(n, sorted(E))
    if kind == "regular3":
        n = (2 * m) // 3
        n += n % 2
        stubs = np.repeat(np.arange(n), 3)
        rng.shuffle(stubs)
        E = set()
        for i in range(0, len(stubs) - 1, 2):
            u, v = int(stubs[i]), int(stubs[i + 1])
            if u != v:
                E.add((min(u, v), max(u, v)))
        return largest_component(n, sorted(E))
    raise ValueError(kind)


# ---------------------------------------------------------------- sheaf on a graph
class GraphSheaf:
    """Constant sheaf R on a connected graph; least squares via a pinned Laplacian."""

    def __init__(self, n, E, exact=None):
        self.n, self.E = n, E
        m = len(E)
        rows = np.repeat(np.arange(m), 2)
        cols = np.array(E, dtype=int).ravel()
        vals = np.tile([-1.0, 1.0], m)
        self.D = csr_matrix((vals, (rows, cols)), shape=(m, n))
        L = (self.D.T @ self.D).tocsc()
        Lr = L[1:, 1:]                               # pin vertex 0 (removes the constant gauge)
        deg = np.asarray(L.diagonal()).ravel()
        if exact is None:
            exact = n <= 20000
        if not exact:
            # hubs and expanders make exact sparse factorisation fill in; use preconditioned CG
            M = diags(1.0 / deg[1:])
            self.method = "cg"
            self.solve = lambda b: cg(Lr, b, M=M, rtol=1e-10, maxiter=5000)[0]
        else:
            self.method = "cholesky"
            self.solve = factorized(Lr)
        self.capacity = m - n + 1                    # connected graph

    def residual(self, y):
        b = self.D.T @ y
        x = np.zeros(self.n)
        x[1:] = self.solve(b[1:])
        return y - self.D @ x


def bfs_slice(q, adj, budget):
    """Edges discovered breadth-first from q, up to `budget` edges (what a retriever returns)."""
    seen, order, got, dq = {q}, [], set(), deque([q])
    while dq and len(order) < budget:
        a = dq.popleft()
        for b, ei in adj[a]:
            if ei not in got:
                got.add(ei)
                order.append(ei)
                if len(order) >= budget:
                    break
            if b not in seen:
                seen.add(b)
                dq.append(b)
    return order


def closing_route(u, v, skip, adj, max_len=60):
    """Shortest path from u to v avoiding edge(s) `skip` (bidirectional BFS); list of edge ids or None."""
    if u == v:
        return []
    skip = skip if isinstance(skip, (set, frozenset)) else {skip}
    pf, pb = {u: None}, {v: None}          # node -> (prev node, edge) from each side
    ff, fb = [u], [v]
    for _ in range(max_len):
        if len(ff) > len(fb):               # expand the smaller frontier
            ff, fb, pf, pb, swapped = fb, ff, pb, pf, True
        else:
            swapped = False
        nxt, meet = [], None
        for a in ff:
            for b, ei in adj[a]:
                if ei in skip or b in pf:
                    continue
                pf[b] = (a, ei)
                if b in pb:
                    meet = b
                    break
                nxt.append(b)
            if meet is not None:
                break
        if swapped:
            ff, fb, pf, pb = fb, ff, pb, pf
            ff_new_is_b = True
        else:
            ff_new_is_b = False
        if meet is not None:
            path = []
            for side in (pf, pb):
                c = meet
                while side[c] is not None:
                    c, ei = side[c]
                    path.append(ei)
            return path
        if ff_new_is_b:
            fb = nxt
        else:
            ff = nxt
        if not ff or not fb:
            return None
    return None


def cycle_slice(q, adj, budget, rng, routes=1):
    """Cycle-aware retrieval (the expansion step's idea): the facts touching q, then for each
    of them the shortest route that closes a cycle through it, then breadth-first fill.
    The retriever does not know which fact is wrong; it treats every fact about q alike."""
    inc = [ei for _, ei in adj[q]]
    order, got = [], set()
    def add(ids):
        for j in ids:
            if j not in got and len(order) < budget:
                got.add(j)
                order.append(j)
    add(inc)
    for k in rng.permutation(len(adj[q])):
        if len(order) >= budget:
            break
        b, ei = adj[q][k]
        avoid = {ei}
        for _ in range(routes):              # routes=2: a second, edge-disjoint closing route
            route = closing_route(q, b, avoid, adj)
            if route is None or len(order) + len([j for j in route if j not in got]) > budget:
                break
            add(route)
            avoid |= set(route)
    if len(order) < budget:
        add(bfs_slice(q, adj, budget))
    return order


def on_cycle(ei, edges_idx, E):
    """Is edge ei on a cycle inside the edge set (i.e. not a bridge of the slice)?"""
    u0, v0 = E[ei]
    adj = {}
    for j in edges_idx:
        if j == ei:
            continue
        u, v = E[j]
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    seen, dq = {u0}, deque([u0])
    while dq:
        a = dq.popleft()
        if a == v0:
            return True
        for b in adj.get(a, ()):
            if b not in seen:
                seen.add(b)
                dq.append(b)
    return False


def slice_residual(edges_idx, E, y):
    nodes = sorted({v for j in edges_idx for v in E[j]})
    ix = {v: i for i, v in enumerate(nodes)}
    sub = [(ix[E[j][0]], ix[E[j][1]]) for j in edges_idx]   # a BFS slice is connected
    S = GraphSheaf(len(nodes), sub)
    return S.residual(y[np.array(edges_idx)])


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


# ---------------------------------------------------------------- experiment
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="grid,ba,regular3")
    ap.add_argument("--sizes", default="1000,10000,100000", help="approximate number of facts (edges)")
    ap.add_argument("--budgets", default="100,300,1000,3000", help="facts a retriever may return per query")
    ap.add_argument("--retrievers", default="bfs,cycle,cycle2",
                    help="bfs (breadth-first), cycle (one closing route per fact), cycle2 (two edge-disjoint routes)")
    ap.add_argument("--trials", type=int, default=100, help="positives (and as many negatives) per graph")
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--delta", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/scale")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    budgets = [int(b) for b in a.budgets.split(",")]
    results = {}
    for kind in a.graphs.split(","):
        for size in [int(s) for s in a.sizes.split(",")]:
            t0 = time.perf_counter()
            n, E = make_graph(kind, size, rng)
            G = GraphSheaf(n, E, exact=(kind == "grid" or n <= 20000))
            t_build = time.perf_counter() - t0
            adj = [[] for _ in range(n)]
            for i, (u, v) in enumerate(E):
                adj[u].append((v, i))
                adj[v].append((u, i))
            x = rng.uniform(0, 1000, size=n)
            y0 = np.array([x[v] - x[u] for u, v in E])
            recs = []
            t_solve = []
            for label in [1] * a.trials + [0] * a.trials:
                ei = int(rng.integers(len(E)))
                q = E[ei][int(rng.integers(2))]
                y = y0 + rng.normal(0, a.sigma, size=len(E))
                if label:
                    y[ei] += a.delta * (1 if rng.random() < 0.5 else -1)
                t1 = time.perf_counter()
                r_full = G.residual(y)
                t_solve.append(time.perf_counter() - t1)
                inc = [j for _, j in adj[q]]                 # facts touching the queried entity
                rec = {"label": label,
                       "full_score": float(np.max(np.abs(r_full[inc]))),
                       "full_loc": int(inc[int(np.argmax(np.abs(r_full[inc])))] == ei),
                       "full_checkable": int(on_cycle(ei, range(len(E)), E)) if len(E) <= 20000 else None}
                for B in budgets:
                    for ret in a.retrievers.split(","):
                        sl = (bfs_slice(q, adj, B) if ret == "bfs" else
                              cycle_slice(q, adj, B, rng, routes=2 if ret == "cycle2" else 1))
                        key = f"{ret}{B}"
                        pos_in = {j: k for k, j in enumerate(sl)}
                        r_s = slice_residual(sl, E, y)
                        inc_s = [j for j in inc if j in pos_in]
                        vals = np.abs(r_s[[pos_in[j] for j in inc_s]])
                        rec[f"{key}_score"] = float(vals.max()) if len(vals) else 0.0
                        rec[f"{key}_loc"] = int(len(vals) > 0 and inc_s[int(np.argmax(vals))] == ei)
                        rec[f"{key}_checkable"] = int(ei in pos_in and on_cycle(ei, sl, E))
                recs.append(rec)
            pos = [r for r in recs if r["label"]]
            neg = [r for r in recs if not r["label"]]
            row = {"facts": len(E), "entities": n, "capacity": G.capacity, "solver": G.method,
                   "build_seconds": round(t_build, 2),
                   "full_solve_seconds_median": round(float(np.median(t_solve)), 4),
                   "full_auroc": round(auroc([r["full_score"] for r in pos], [r["full_score"] for r in neg]), 3),
                   "full_loc": round(float(np.mean([r["full_loc"] for r in pos])), 3)}
            fc = [r["full_checkable"] for r in pos if r["full_checkable"] is not None]
            if fc:
                row["full_checkable"] = round(float(np.mean(fc)), 3)
            for B in budgets:
                for ret in a.retrievers.split(","):
                    key = f"{ret}{B}"
                    row[key] = {
                        "auroc": round(auroc([r[f"{key}_score"] for r in pos], [r[f"{key}_score"] for r in neg]), 3),
                        "loc": round(float(np.mean([r[f"{key}_loc"] for r in pos])), 3),
                        "checkable": round(float(np.mean([r[f"{key}_checkable"] for r in pos])), 3),
                        "approx_context_tokens": 20 * B}
            results[f"{kind}/{len(E)}"] = row
            print(kind, json.dumps(row), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "summary.json").write_text(json.dumps({"args": vars(a), "results": results}, indent=2),
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
