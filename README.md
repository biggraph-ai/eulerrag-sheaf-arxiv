# EulerRAG sheaf pilots

Code, prompts and results for the paper

> **When Can Retrieved Evidence Check Itself? A Unifying Operator and Sheaf Capacity for Graph RAG**
> Nageswar Keetha, BigGraph AI, 2026.
> Paper: [alphaXiv](https://www.alphaxiv.org/pdf/2612.eulerrag-sheaf-capacity-graph-rag) · Code archive: [doi:10.5281/zenodo.24813804](https://doi.org/10.5281/zenodo.24813804)

The paper shows that common graph RAG retrievers are instances of one retrieval operator, and that the instances in wide use return witnesses (edgeless sets or trees) that cannot check themselves. A cellular sheaf on the retrieved witness turns checkability into a number: the capacity dim H¹ = dim H⁰ − χ, refined to an *independent capacity* that ignores copies of one source. This repository holds the four pilots that test those claims.

| Pilot | Question | Script | LLM needed |
|---|---|---|---|
| A | Two-context conflicts (MAGIC): does the sheaf residual beat the pairwise verifier it is built from? (No.) | `scripts/run_magic_pilot.py`, `scripts/analyze_offline.py` | yes |
| B | Conflicts visible only around cycles: where pairwise checks are blind, does the residual see them? Do copies add real checks? | `scripts/synthetic_pilot.py` | no |
| C | The same conflicts as text about fictional events: the residual on LLM-extracted claims against direct LLM readers, from 7 to 142 documents | `scripts/text_cycle_pilot.py` | yes |
| D | Knowledge graphs of 1,000–100,000 facts: breadth-first vs cycle-aware retrieval, against the best any reader could do with the retrieved slice | `scripts/scale_pilot.py` | no |

## What is here

| Path | Contents |
|---|---|
| `eulerrag/sheaf.py` | `CellularSheaf`: coboundary δ, sheaf Laplacian, least-squares residual (`inc`), capacity dim H¹, Euler characteristic, gap-based localisation |
| `eulerrag/claims.py` | The signed claim sheaf: ground vertex, observation edges, support maps (1, 1), contradiction maps (−1, 1), 2-hop path claims |
| `eulerrag/llm.py` | OpenAI wrapper with a disk cache (extraction, pair verification, paraphrase negatives, direct detection) |
| `eulerrag/baselines.py` | Maximum pairwise contradiction (ArbGraph-style), triad imbalance (structural balance), direct LLM detection |
| `eulerrag/pipeline.py`, `magic.py`, `metrics.py` | Scoring of one context pair, MAGIC loader, localisation and AUROC with bootstrap CIs |
| `scripts/` | The four pilots above, plus `list_models.py` (lists the chat models your key can use) |
| `results/` | Per-example rows and summaries for every run reported in the paper (see below) |
| `MAGIC/` | A copy of the MAGIC dataset (CC-BY-4.0), included so Pilot A can be rerun from this archive |
| `tests/` | Numpy-only checks of the propositions the code relies on, and an end-to-end run with a stub LLM |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # no API key needed
export OPENAI_API_KEY=sk-...                # for Pilots A and C only; never commit it
```

The key is read from the environment only. It is never written to code, the cache or the logs.

## Reproducing the paper's numbers

```bash
# Pilot A (MAGIC, GPT-4o-mini)
python scripts/run_magic_pilot.py --data-dir MAGIC --per-file 25 --mode llm    --out results/llm
python scripts/run_magic_pilot.py --data-dir MAGIC --per-file 25 --mode oracle --out results/oracle

# Pilot B (no LLM): delta = 2, 4, 8 sigma
python scripts/synthetic_pilot.py --trials 400 --delta 4 --out results/synthetic/delta4

# Pilot C: corrected run (v2), step-by-step readers
python scripts/text_cycle_pilot.py --per-cell 30 --v2 --direct-cot --out results/text_cycle_v2_cot
python scripts/text_cycle_pilot.py --per-cell 30 --v2 --model gpt-4o --direct-cot --out results/text_cycle_v2_4o_cot
python scripts/text_cycle_pilot.py --per-cell 30 --v2 --direct-model gpt-5.4-mini --direct-cot --out results/text_cycle_v2_r_mini
python scripts/text_cycle_pilot.py --per-cell 30 --v2 --direct-model gpt-6.2-sol  --direct-cot --out results/text_cycle_v2_r_sol
python scripts/text_cycle_pilot.py --per-cell 15 --v2 --direct-model gpt-6.2-sol  --direct-cot --grids 6x8  --out results/text_cycle_sol_82
python scripts/text_cycle_pilot.py --per-cell 15 --v2 --direct-model gpt-6.2-sol  --direct-cot --grids 8x10 --out results/text_cycle_sol_142

# Pilot D (no LLM)
python scripts/scale_pilot.py --trials 100 --out results/scale
```

Model names change as providers retire them; `python scripts/list_models.py` shows what your key can use. LLM results depend on the model and the date of the run.

Where the paper's numbers come from:

| Paper | Files |
|---|---|
| Pilot A, detection (Table 4) | `results/llm/summary.json` |
| Pilot A, equal-budget localisation | `results/magic/llm_equal_budget.json`, `results/magic/oracle_equal_budget.json` |
| Pilot B (Table 5 and text) | `results/synthetic/delta{1,2,4}/summary.json` (delta 1, 2, 4 = 2σ, 4σ, 8σ) |
| Pilot C (Table 6) | `results/text_cycle/*_v2_*summary.json` |
| Pilot C, 82 and 142 documents | `results/text_cycle/r_gpt62sol_82docs_summary.json`, `r_gpt62sol_142docs_summary.json` |
| Pilot C, first run and code-writing reader | `results/text_cycle/*_v1_summary.json`, `code_4o_v2_summary.json` |
| Pilot D (Table 7) | `results/scale/summary.json` |

Two folders are leftovers and are not used in the paper: `results/text_cycle_v2/` (a run stopped after 39 rows) and `results/text_cycle_v2_reasoning/` (an empty run with a retired model).

## Caveats

- **Pilot A negatives** are LLM paraphrases, because MAGIC has no conflict-free pairs; detection AUROC is an upper bound.
- **Pilots B and D** use exact restriction maps and synthetic data, and Pilot D's retriever is given the graph structure.
- **Pilot C, first run** had an ambiguous sentence template and direct readers that could not reason; the paper reports the corrected run (`--v2 --direct-cot`) and states both faults.
- **The code-writing reader** in Pilot C ran in a restricted sandbox that blocked many imports, so its result is not a fair test.

## Citation

```bibtex
@misc{keetha2026checkable,
  title        = {When Can Retrieved Evidence Check Itself? A Unifying Operator and Sheaf Capacity for Graph {RAG}},
  author       = {Keetha, Nageswar},
  year         = {2026},
  howpublished = {alphaXiv},
  url          = {https://www.alphaxiv.org/pdf/2612.eulerrag-sheaf-capacity-graph-rag}
}

@misc{keetha2026code,
  title     = {{EulerRAG} Sheaf Pilots: Code for ``When Can Retrieved Evidence Check Itself?''},
  author    = {Keetha, Nageswar},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24813804}
}
```

If you use the MAGIC data, cite Lee, Lee and Kim, *MAGIC: A Multi-Hop and Graph-Based Benchmark for Inter-Context Conflicts in Retrieval-Augmented Generation*, Findings of EMNLP 2025.

## AI assistance

The research idea and direction are the author's. Literature search, drafting, code and the synthetic pilots were done with substantial assistance from Claude (Anthropic); the paper is published on the alphaXiv AI Track and discloses this.

## License

MAGIC data in `MAGIC/`: CC-BY-4.0, by the MAGIC authors (see `MAGIC/LICENSE`). Code: license to be added by BigGraph AI.
