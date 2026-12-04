# eulerrag-sheaf

Pilot code for **EulerRAG Paper A**, *A Unifying Operator for Graph RAG with Sheaf-Theoretic Evidence Consistency* (Nageswar Keetha, BigGraph AI).

It tests hypothesis **H3** on the [MAGIC](https://github.com/HYU-NLP/MAGIC) knowledge-conflict benchmark: on the same LLM verifier, does the **sheaf residual** detect inter-context conflicts, and find where they are, better than simpler aggregations?

## What is here

| File | Contents |
|---|---|
| `eulerrag/sheaf.py` | `CellularSheaf`: coboundary δ, sheaf Laplacian, least-squares residual (`inc`), cycle capacity dim H¹, Euler characteristic, frustration, gap-based localisation (Prop. 6) |
| `eulerrag/claims.py` | The signed claim sheaf: a ground vertex, observation edges, support maps (1, 1), contradiction maps (−1, 1), and 2-hop path claims for multi-hop conflicts |
| `eulerrag/llm.py` | OpenAI wrapper with a disk cache, used for triple extraction, pair verification, paraphrase negatives and the direct-detection baseline |
| `eulerrag/baselines.py` | Max pairwise contradiction (ArbGraph-style aggregation), SIGMA-style triad imbalance, direct LLM detection |
| `eulerrag/pipeline.py` | Scores one context pair with every method |
| `eulerrag/magic.py`, `metrics.py` | MAGIC loader, localisation (LOC all/any), AUROC with bootstrap CI |
| `scripts/run_magic_pilot.py` | The pilot itself |
| `scripts/analyze_offline.py` | Re-scores a finished MAGIC run from the LLM cache alone (no API calls), comparing ranking methods at equal budget against verifier-confidence, edge-count and set-difference baselines |
| `scripts/synthetic_pilot.py` | Controlled pilot with no LLM: conflicts visible only around cycles; single, independent and copied reports; pairwise, triangle-check and sheaf methods |
| `scripts/text_cycle_pilot.py` | The same conflicts written as text about fictional events: the sheaf on LLM-extracted claims against direct LLM reading, at 7, 17 and 31 documents |
| `scripts/scale_pilot.py` | Scale pilot with no LLM: knowledge graphs of 1,000 to 100,000 facts; the whole-graph sheaf against the best any reader could do with a retrieved slice of B facts |
| `results/` | Committed summaries: `magic/` (Pilot A) and `synthetic/delta{1,2,4}` (Pilot B) |
| `tests/` | Numpy-only checks of Props. 3, 4, 7, odd-cycle frustration, localisation, and an end-to-end run with a stub LLM |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # needs no API key

git clone https://github.com/HYU-NLP/MAGIC  # CC-BY-4.0
export OPENAI_API_KEY=sk-...                # set it in your shell; never commit it
```

The key is read from the environment and only from there. It is never written to code, to the cache or to the logs. `.env` is in `.gitignore`.

## Run

```bash
# Realistic: the LLM extracts triples. Paraphrase negatives give ID AUROC.
python scripts/run_magic_pilot.py --data-dir MAGIC --per-file 25 --mode llm

# Oracle triples from MAGIC's subgraphs. Isolates the verifier and the aggregation.
python scripts/run_magic_pilot.py --data-dir MAGIC --per-file 25 --mode oracle
```

`--data-dir` must contain MAGIC's `*-hop_conflict.json` files. The script searches subfolders recursively. `--per-file 25` across MAGIC's files comes to roughly 200–250 positives. With `gpt-4o-mini` that should cost about a dollar or two, but this is an estimate that has not yet been measured. Responses are cached in `.cache/llm.jsonl`, so a rerun costs nothing.

Outputs go to `results/magic_pilot/`:
- `rows.jsonl` holds every score for every example.
- `summary.json` holds AUROC with a 95% CI per method, LOC all/any for the sheaf and for direct detection, results by hop, the share of witnesses with positive capacity, and token usage.

## Next run (needs your key)

```bash
python scripts/text_cycle_pilot.py --per-cell 30 --out results/text_cycle
python scripts/text_cycle_pilot.py --per-cell 30 --model gpt-4o --out results/text_cycle_4o
python scripts/synthetic_pilot.py --trials 400 --delta 4      # no key needed
```

## What the pilot does and does not show

- **Data.** Every MAGIC pair contains a conflict, so the negatives here are LLM paraphrases of `context1`. They are easier than natural conflict-free pairs. Read ID AUROC as an upper bound, and give LOC on positives the most weight.
- **Localisation.** Gold labels are the perturbed triples, grouped by conflict. A conflict counts as found when any one of its triples is predicted, which for multi-hop means any edge of the path. `loc_all` (every conflict in the example found) is MAGIC's LOC, and is reported alongside precision and the number of triples predicted. A method that predicts more triples gets higher recall, so compare methods on recall and precision together.
- **Multi-hop limit.** The claim sheaf composes paths of up to 2 hops, but most MAGIC multi-hop conflicts are 3-edge paths.
- **Baselines.** All the baselines share the sheaf method's verifier. Any gap between them therefore comes from the aggregation, which is the claim H3 makes.
- **Boundary cut.** The Goswami boundary-cut baseline needs a query and retrieval, so it is evaluated in the GRACE/QA phase, not here.
- **Model.** Results depend on the model. Report the model name and the date of the run.

## License

Code: to be set by BigGraph AI before release. MAGIC data: CC-BY-4.0, by the MAGIC authors. Cite their paper if you use it.
