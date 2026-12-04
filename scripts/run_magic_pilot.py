#!/usr/bin/env python
"""H3 pilot on MAGIC: does the sheaf residual detect and localise inter-context
conflicts better than the baselines that share its verifier?

Examples
  export OPENAI_API_KEY=...            # never put the key in code
  python scripts/run_magic_pilot.py --data-dir MAGIC/dataset --per-file 25 --mode llm
  python scripts/run_magic_pilot.py --data-dir MAGIC/dataset --per-file 25 --mode oracle

Modes
  llm     the LLM extracts triples from both contexts (realistic). Negatives are
          (context1, paraphrase of context1) pairs, since MAGIC has no
          conflict-free pairs; identification AUROC is reported on these.
  oracle  triples come from MAGIC's own subgraph and perturbed triplets, so only
          the verifier is an LLM. Reports localisation only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eulerrag.llm import LLM  # noqa: E402
from eulerrag.magic import load_magic  # noqa: E402
from eulerrag.metrics import auroc, bootstrap_ci, localisation  # noqa: E402
from eulerrag.pipeline import score_pair  # noqa: E402

METHODS = ["score_sheaf_inc", "score_sheaf_frustration", "score_max_contradiction",
           "score_triad_imbalance", "score_direct_llm"]


def oracle_triples(ex):
    """MAGIC's construction: context1 = subgraph + original triple(s),
    context2 = subgraph + perturbed triple(s)."""
    return list(ex.subgraph) + list(ex.original), list(ex.subgraph) + ex.perturbed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--mode", choices=["llm", "oracle"], default="llm")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--per-file", type=int, default=25, help="examples sampled per MAGIC file")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-multihop", action="store_true")
    ap.add_argument("--no-direct", action="store_true", help="skip the direct-LLM baseline")
    ap.add_argument("--out", default="results/magic_pilot")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    by_file = defaultdict(list)
    for ex in load_magic(args.data_dir):
        by_file[(ex.hop, ex.n_conflicts)].append(ex)
    sample = []
    for key in sorted(by_file):
        exs = by_file[key]
        rng.shuffle(exs)
        sample += exs[: args.per_file]
    print(f"{len(sample)} positive examples from {len(by_file)} files", flush=True)

    llm = LLM(model=args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as f:
        for i, ex in enumerate(sample):
            t1 = t2 = None
            if args.mode == "oracle":
                t1, t2 = oracle_triples(ex)
            res = score_pair(llm, ex.context1, ex.context2, t1, t2,
                             multihop=not args.no_multihop, run_direct=not args.no_direct)
            res.update(uid=ex.uid, hop=ex.hop, n_conflicts=ex.n_conflicts, label=1)
            res.update({f"sheaf_{k}": v for k, v in localisation(res["pred_sheaf"], ex.conflicts).items()})
            if "pred_direct_llm" in res:
                res.update({f"direct_{k}": v for k, v in localisation(res["pred_direct_llm"], ex.conflicts).items()})
            rows.append(res)
            f.write(json.dumps(res) + "\n")

            if args.mode == "llm":
                para = llm.paraphrase(ex.context1)
                neg = score_pair(llm, ex.context1, para, multihop=not args.no_multihop,
                                 run_direct=not args.no_direct)
                neg.update(uid=ex.uid + "-neg", hop=ex.hop, n_conflicts=0, label=0)
                rows.append(neg)
                f.write(json.dumps(neg) + "\n")
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(sample)}  calls={llm.calls}  "
                      f"tokens={llm.prompt_tokens + llm.completion_tokens}", flush=True)

    summary = {"mode": args.mode, "model": args.model, "n_rows": len(rows),
               "llm_calls": llm.calls, "prompt_tokens": llm.prompt_tokens,
               "completion_tokens": llm.completion_tokens}
    labels = [r["label"] for r in rows]
    if len(set(labels)) == 2:
        summary["auroc"] = {}
        for m in METHODS:
            if all(m in r for r in rows):
                s = [r[m] for r in rows]
                summary["auroc"][m] = {"auroc": auroc(s, labels), "ci95": bootstrap_ci(s, labels)}
    pos = [r for r in rows if r["label"] == 1]
    def mean(rs, k):
        v = [r[k] for r in rs if k in r and r[k] == r[k]]          # skip NaN
        return round(sum(v) / len(v), 4) if v else None

    keys = [f"{m}_{k}" for m in ("sheaf", "direct")
            for k in ("loc_all", "loc_any", "recall", "precision", "n_pred")]
    summary["localisation"] = {k: mean(pos, k) for k in keys}
    groups = defaultdict(list)
    for r in pos:
        groups[f"{r['hop']}-{r['n_conflicts']}"].append(r)
    summary["by_file"] = {g: {k: mean(rs, k) for k in keys + ["capacity", "n_contradict"]}
                          for g, rs in sorted(groups.items())}
    summary["verifier_found_no_contradiction"] = sum(r["n_contradict"] == 0 for r in pos) / max(len(pos), 1)
    summary["share_capacity_positive"] = sum(r["capacity"] > 0 for r in rows) / len(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
