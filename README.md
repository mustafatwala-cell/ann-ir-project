# Recall-latency trade-offs of HNSW, IVF and Flat search on MS MARCO

Course project, Topic 12 (Approximate nearest-neighbour indexes).
Research question: *On MS MARCO passage retrieval, how do HNSW, IVF and exact (flat) search trade off
recall, effectiveness (MRR@10, nDCG@10), latency, index size and build time?*

## Run everything
```bash
pip install -r requirements.txt        # Java 21+ is needed for Pyserini (BM25)
bash run_all.sh                        # or: bash run_all.sh configs/default.yaml
```
All outputs go to `work/` (`work/results/*.csv`, `work/results/error_examples.md`). Seeds are fixed in
`configs/default.yaml`. Start with the default 1M-passage subset (`dataset.max_docs`), then set it to
`null` for the full 8.8M collection. Encoding needs a GPU; HNSW build on 8.8M vectors takes hours and
~30 GB RAM, so budget for it.

## Check the code first (no downloads)
```bash
python src/smoke_test.py               # synthetic data; prints SMOKE TEST OK
```
Numbers from the smoke test mean nothing; they only show the pipeline runs.

## Pipeline
| Step | File | What it does |
|---|---|---|
| 1 | `src/prepare_data.py` | MS MARCO dev/small split into **tune** (1000 q) and **test**; TREC DL 2019/2020 as extra test sets |
| 2 | `src/encode.py` | TAS-B bi-encoder embeddings |
| 3 | `src/bm25.py` | BM25 baseline, k1/b grid-searched on **tune only** |
| 4 | `src/run_ann.py` | FAISS Flat, HNSW (M, efSearch), IVF (nlist, nprobe); latency, QPS, size, build time, ANN recall |
| 5 | `src/evaluate.py` | ir_measures metrics; picks matched operating points (target ANN recall) **on tune only** |
| 6 | `src/significance.py` | paired t-test and randomisation test vs flat, raw p-values + number of comparisons |
| 7 | `src/error_analysis.py` | per query-type / length breakdown and the largest losses with passages |

## Before you trust the numbers (required by the course)
1. Compare `flat` and `bm25` on MS MARCO dev and DL19/DL20 with published numbers for the same model
   and data (model card, Pyserini reproduction pages). If they differ, explain why.
2. Never choose parameters on `test`, `dl19` or `dl20`.
3. Report latency hardware (CPU, threads, RAM) in the paper.

## Metrics
`ir_measures` computes all metrics (no hand-written metric code). MS MARCO dev uses binary labels;
DL19/DL20 use `rel=2` as relevant for MRR and Recall (see `measures` in the config).

## Precomputed results
`results/` contains the CSVs produced by the pipeline on the default 1M-passage configuration
(free-tier Google Colab, CPU-only FAISS, 2 vCPUs). They are the exact numbers used in `paper/paper_main.tex`.
`python src/make_figure.py results paper` regenerates `paper/pareto.pdf` from them.
Expect a long run: the HNSW builds alone take roughly 28-38 minutes.
Latency numbers depend on the machine and are noisy on shared hardware.

## Environment
Python 3 (Google Colab). Library versions are pinned in `requirements.txt` (the versions installed by
`pip install -r requirements.txt` on Colab; `torch` is the CPU build). Java 21+ is required for Pyserini.
