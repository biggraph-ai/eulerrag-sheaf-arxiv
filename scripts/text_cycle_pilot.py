#!/usr/bin/env python
"""Real-text pilot: cycle-only conflicts, sheaf vs direct LLM, as evidence grows.

Each example is a set of short documents about fictional events (so the model has
no prior knowledge). Every document states one relative date: "event B happened
d years after event A". No two documents concern the same pair of events, so no
pairwise check can see a conflict. In positives one document is off by 2-6 years,
which breaks every cycle through it.

  sheaf   the LLM extracts (A, B, d) from each document; the constant sheaf R is fit
          by least squares; detection = largest residual, localisation = its document
  direct  the LLM reads all documents and says whether they are consistent and,
          if not, which document is wrong (confidence and document id)

Grid sizes 2x3, 3x4 and 4x5 (7, 17 and 31 documents) test whether the direct
reader degrades as the evidence grows while the sheaf does not.

  export OPENAI_API_KEY=...
  python scripts/text_cycle_pilot.py --per-cell 30 --out results/text_cycle
  python scripts/text_cycle_pilot.py --per-cell 30 --model gpt-4o --out results/text_cycle_4o
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eulerrag.llm import LLM  # noqa: E402

SYL = ["var", "nol", "tes", "brin", "kor", "mael", "dun", "sav", "ith", "rok", "pel", "zan",
       "ost", "wyr", "cal", "fen", "gor", "lis", "tam", "quo"]
KINDS = ["the founding of", "the flood of", "the coronation at", "the treaty of",
         "the fire of", "the charter of", "the siege of", "the census of"]
TEMPLATES_V2 = [                       # v2: no ambiguous "which came later"
    "{b} took place {d} years after {a}.",
    "{a} came first; {b} followed {d} years later.",
    "{a} preceded {b} by {d} years.",
    "Chroniclers date {b} to {d} years after {a}.",
]
TEMPLATES = [
    "{b} took place {d} years after {a}.",
    "Records show that {d} years separated {a} from {b}, which came later.",
    "{a} preceded {b} by {d} years.",
    "Chroniclers date {b} to {d} years after {a}.",
]


def names(n, rng):
    out, seen = [], set()
    while len(out) < n:
        w = (SYL[rng.integers(len(SYL))] + SYL[rng.integers(len(SYL))]).capitalize()
        k = KINDS[rng.integers(len(KINDS))]
        if w not in seen:
            seen.add(w)
            out.append(f"{k} {w}")
    return out


def _cap(s):
    return s[:1].upper() + s[1:]


def _ent(s):
    s = str(s).strip().lower().rstrip(".")
    return s[4:] if s.startswith("the ") else s


def grid(R, C):
    idx = lambda r, c: r * C + c
    E = [(idx(r, c), idx(r, c + 1)) for r in range(R) for c in range(C - 1)]
    E += [(idx(r, c), idx(r + 1, c)) for r in range(R - 1) for c in range(C)]
    return R * C, E


def make_example(R, C, positive, rng, templates=None):
    templates = templates or TEMPLATES
    n, E = grid(R, C)
    years = rng.integers(0, 300, size=n)
    nm = names(n, rng)
    docs, truth = [], []
    for (u, v) in E:
        a, b = (u, v) if years[v] >= years[u] else (v, u)
        truth.append((a, b, int(years[b] - years[a])))
    bad = int(rng.integers(len(truth))) if positive else None
    order = rng.permutation(len(truth))
    for j, i in enumerate(order):
        a, b, d = truth[i]
        if i == bad:
            d = max(1, d + int(rng.choice([-1, 1]) * rng.integers(2, 7)))
        t = templates[rng.integers(len(templates))]
        docs.append({"id": j, "text": _cap(t.format(a=nm[a], b=nm[b], d=d)), "src": int(i)})
    bad_doc = next((dd["id"] for dd in docs if dd["src"] == bad), None)
    return {"names": nm, "docs": docs, "bad_doc": bad_doc, "n_docs": len(docs)}


def extract(llm, docs, chunk=0):
    if chunk and len(docs) > chunk:
        return [r for i in range(0, len(docs), chunk) for r in extract(llm, docs[i:i + chunk])]
    lines = "\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    prompt = ("Each numbered document states how many years separate two events. For every "
              "document return the earlier event, the later event and the number of years.\n"
              'Return {"items": [{"id": k, "earlier": "...", "later": "...", "years": n}, ...]}.\n\n'
              + lines)
    out = llm.json(prompt).get("items", [])
    rows = []
    for it in out:
        try:
            rows.append((int(it["id"]), _ent(it["earlier"]), _ent(it["later"]), float(it["years"])))
        except Exception:
            continue
    return rows


def sheaf_scores(rows):
    ents = sorted({e for _, a, b, _ in rows for e in (a, b)})
    ix = {e: i for i, e in enumerate(ents)}
    if not rows:
        return 0.0, None, 0
    D = np.zeros((len(rows), len(ents)))
    y = np.zeros(len(rows))
    for k, (_, a, b, d) in enumerate(rows):
        D[k, ix[a]], D[k, ix[b]], y[k] = -1.0, 1.0, d
    xh, *_ = np.linalg.lstsq(D, y, rcond=None)
    r = np.abs(y - D @ xh)
    cap = len(rows) - int(np.linalg.matrix_rank(D))
    return float(r.max()), rows[int(r.argmax())][0], cap


def direct(llm, docs, cot=False):
    lines = "\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    if cot:
        prompt = ("The numbered documents each state how many years separate two events. Check "
                  "whether all documents can be true at the same time. Work it out explicitly: fix "
                  "one event at year 0, propagate years along the documents, and note every document "
                  "that disagrees with years already assigned. Then decide. If they cannot all be "
                  "true, identify the single document most likely to be wrong.\n"
                  'Return {"reasoning": "...", "consistent": true|false, '
                  '"confidence_inconsistent": 0.0-1.0, "wrong_document": k or null}.\n\n' + lines)
    else:
        prompt = ("The numbered documents each state how many years separate two events. Check "
                  "whether all documents can be true at the same time. If they cannot, identify "
                  "the single document most likely to be wrong.\n"
                  'Return {"consistent": true|false, "confidence_inconsistent": 0.0-1.0, '
                  '"wrong_document": k or null}.\n\n' + lines)
    o = llm.json(prompt)
    try:
        conf = float(o.get("confidence_inconsistent", 0.0))
    except Exception:
        conf = 0.0
    if cot and o.get("consistent") is True:  # trust an explicit verdict over a stale confidence
        conf = min(conf, 0.5)
    wd = o.get("wrong_document")
    try:
        wd = int(wd) if wd is not None else None
    except Exception:
        wd = None
    return conf, wd


def _run_code(src, docs, timeout=10):
    """Run model-written `check(docs)` in a separate, restricted process."""
    harness = (
        "import builtins, json, sys\n"
        "_ri = builtins.__import__\n"
        "def _gi(name, *a, **k):\n"
        "    if name.split('.')[0] not in ('re', 'math'):\n"
        "        raise ImportError('only re and math may be imported')\n"
        "    return _ri(name, *a, **k)\n"
        "src = open(sys.argv[1], encoding='utf-8').read()\n"
        "docs = json.loads(sys.stdin.read())\n"
        "_exec = builtins.exec\n"
        "builtins.__import__ = _gi\n"
        "for bad in ('open', 'exec', 'eval', 'compile', 'input', 'breakpoint'):\n"
        "    builtins.__dict__.pop(bad, None)\n"
        "ns = {}\n"
        "_exec(src, ns)\n"
        "out = ns['check'](docs)\n"
        "sys.stdout.write(json.dumps({'inconsistency': float(out.get('inconsistency', 0) or 0),\n"
        "                             'wrong_document': out.get('wrong_document')}))\n"
    )
    with tempfile.TemporaryDirectory() as td:
        sp, hp = Path(td) / "model_code.py", Path(td) / "harness.py"
        sp.write_text(src, encoding="utf-8")
        hp.write_text(harness, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(hp), str(sp)], input=json.dumps(docs),
                               capture_output=True, text=True, timeout=timeout, cwd=td)
            if r.returncode != 0:
                return None, (r.stderr.strip().splitlines() or ["error"])[-1][:200]
            return json.loads(r.stdout), None
        except subprocess.TimeoutExpired:
            return None, "timeout"
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)[:200]


def code_reader(llm, docs):
    """Baseline: the LLM writes a checker in Python; we run it on the documents."""
    lines = "\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    prompt = ("The numbered documents each state how many years separate two events. Write a "
              "Python function check(docs) that decides whether all documents can be true at the "
              "same time. docs is a list of {\"id\": int, \"text\": str}, exactly the documents "
              "below. Return {\"inconsistency\": a number >= 0 (0 if all can be true; larger means "
              "more inconsistent), \"wrong_document\": the id of the single document most likely "
              "to be wrong, or None}. Parse the texts inside the function; do not hard-code the "
              "answer. Only the modules re and math may be imported.\n"
              'Return {"code": "..."}.\n\n' + lines)
    src = str(llm.json(prompt).get("code", ""))
    payload = [{"id": d["id"], "text": d["text"]} for d in docs]
    out, err = _run_code(src, payload) if src else (None, "no code")
    if out is None:
        return 0.0, None, err
    wd = out.get("wrong_document")
    try:
        wd = int(wd) if wd is not None else None
    except Exception:
        wd = None
    return float(out["inconsistency"]), wd, None


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--per-cell", type=int, default=30, help="positives (and as many negatives) per grid size")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/text_cycle")
    ap.add_argument("--direct-cot", action="store_true",
                    help="let the direct reader reason step by step before its verdict")
    ap.add_argument("--direct-model", default=None,
                    help="model for the direct reader only, e.g. a reasoning model such as o4-mini")
    ap.add_argument("--code-reader", action="store_true",
                    help="add the baseline in which the LLM writes a Python checker that we run")
    ap.add_argument("--grids", default="2x3,3x4,4x5",
                    help="grid sizes; RxC gives R*(C-1)+(R-1)*C documents, e.g. 6x8=82, 8x10=142")
    ap.add_argument("--v2", action="store_true",
                    help="unambiguous templates and extraction in chunks of 8 documents (fixes found in run 1)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    llm = LLM(model=a.model)
    dllm = LLM(model=a.direct_model) if a.direct_model else llm
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"model": a.model, "direct_model": a.direct_model or a.model,
               "direct_cot": a.direct_cot, "code_reader": a.code_reader, "v2": a.v2, "cells": {}}
    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as f:
        grids = [tuple(int(v) for v in g.lower().split("x")) for g in a.grids.split(",")]
        for R, C in grids:
            recs = []
            for label in [1] * a.per_cell + [0] * a.per_cell:
                ex = make_example(R, C, bool(label), rng, TEMPLATES_V2 if a.v2 else None)
                t0, e0 = time.perf_counter(), llm.prompt_tokens + llm.completion_tokens
                rows = extract(llm, ex["docs"], chunk=8 if a.v2 else 0)
                t1 = time.perf_counter()
                s_score, s_doc, cap = sheaf_scores(rows)
                t2 = time.perf_counter()
                ext_tok = llm.prompt_tokens + llm.completion_tokens - e0
                d0 = dllm.prompt_tokens + dllm.completion_tokens
                d_conf, d_doc = direct(dllm, ex["docs"], cot=a.direct_cot)
                t3 = time.perf_counter()
                dir_tok = dllm.prompt_tokens + dllm.completion_tokens - d0
                if a.code_reader:
                    c_score, c_doc, c_err = code_reader(dllm, ex["docs"])
                rec = {"grid": f"{R}x{C}", "n_docs": ex["n_docs"], "label": label, "bad_doc": ex["bad_doc"],
                       "extracted": len(rows), "capacity": cap,
                       "sheaf_score": s_score, "sheaf_doc": s_doc, "direct_conf": d_conf, "direct_doc": d_doc,
                       # cost; a cached call costs 0 tokens and almost no time, so means skip those
                       "sheaf_tokens": ext_tok, "sheaf_seconds": round(t2 - t0, 3),
                       "solve_seconds": round(t2 - t1, 4),
                       "direct_tokens": dir_tok, "direct_seconds": round(t3 - t2, 3)}
                if a.code_reader:
                    rec.update(code_score=c_score, code_doc=c_doc, code_error=c_err)
                recs.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if len(recs) % 5 == 0:
                    print(f"  {R}x{C}: {len(recs)}/{2 * a.per_cell}", flush=True)
            pos = [r for r in recs if r["label"] == 1]
            neg = [r for r in recs if r["label"] == 0]
            cell = {
                "n_docs": recs[0]["n_docs"],
                "sheaf_auroc": auroc([r["sheaf_score"] for r in pos], [r["sheaf_score"] for r in neg]),
                "direct_auroc": auroc([r["direct_conf"] for r in pos], [r["direct_conf"] for r in neg]),
                "sheaf_loc": float(np.mean([r["sheaf_doc"] == r["bad_doc"] for r in pos])),
                "direct_loc": float(np.mean([r["direct_doc"] == r["bad_doc"] for r in pos])),
                "extraction_complete": float(np.mean([r["extracted"] == r["n_docs"] for r in recs])),
            }
            for m in ("sheaf", "direct"):
                live = [r for r in recs if r[f"{m}_tokens"] > 0]
                cell[f"{m}_tokens_per_example"] = float(np.mean([r[f"{m}_tokens"] for r in live])) if live else None
                cell[f"{m}_seconds_per_example"] = float(np.mean([r[f"{m}_seconds"] for r in live])) if live else None
            cell["solve_seconds_max"] = float(max(r["solve_seconds"] for r in recs))
            if a.code_reader:
                cell["code_auroc"] = auroc([r["code_score"] for r in pos], [r["code_score"] for r in neg])
                cell["code_loc"] = float(np.mean([r["code_doc"] == r["bad_doc"] for r in pos]))
                cell["code_failed"] = float(np.mean([r["code_error"] is not None for r in recs]))
            summary["cells"][f"{R}x{C}"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in cell.items()}
            print(f"{R}x{C}", json.dumps(summary["cells"][f"{R}x{C}"]), flush=True)
    summary.update(llm_calls=llm.calls + (dllm.calls if dllm is not llm else 0),
                   prompt_tokens=llm.prompt_tokens + (dllm.prompt_tokens if dllm is not llm else 0),
                   completion_tokens=llm.completion_tokens + (dllm.completion_tokens if dllm is not llm else 0))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
