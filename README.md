# IncidentBench

A 93-question multi-hop retrieval benchmark over an 801-document frozen corpus covering **7 viral 2025–2026 incidents**, designed to evaluate various retrieval systems.

- **Hugging Face Dataset**: [`adamsoliev/IncidentBench`](https://huggingface.co/datasets/adamsoliev/IncidentBench)
- **Anti-contamination**: BrowseComp-Plus-style XOR obfuscation on `queries` + unique canary string (`INCIDENTBENCH:2026:DO_NOT_TRAIN:7f9a3e1c-4b2d-4e8a-9c51-8e2f4a6b1d09`)

![IncidentBench Benchmark Results](figures/benchmark_comparison.png)

## Why IncidentBench

IncidentBench is an experiment in building a retrieval benchmark that is realistic and representative of the actual searches people and agents perform. It was inspired by **BrowseComp-Plus**, **EnterpriseRAG-Bench**, and the **SID-1** and **SID-2** technical reports.

I picked viral incidents deliberately: because they generated intense public scrutiny across multiple organizations and commentators, I was reasonably guaranteed to find interesting, fact-based questions that people had already asked in public—questions that naturally require piecing together multiple sources (multi-hop) and can be verified directly against the underlying documents, rather than using LLMs to generate synthetic questions:

- **Grounded in public discussions**: Every question comes from public discourse (Hacker News, LessWrong, Congressional oversight letters, and engineering blogs) with verbatim `provenance_url` and `provenance_quote`.
- **Verified multi-hop labels**: Every item carries an explicit Proof DAG with deterministic UTF-8 byte-offset span anchors (`241/241` spans verified), minimal hitting-set evidence paths, masked Leave-One-Out necessity pruning, causal perturbation checks, corpus-wide false-negative auditing (`negative_exclusion_union`), and dual-model blind oracle verification.
- **Realistic corpus distractions**: Alongside primary and third-party coverage of the 7 target incidents, the 801-document corpus includes 248 same-vendor sibling-incident documents (e.g., earlier AWS US-East-1 postmortems, other Cloudflare 2019–2026 outages, Next.js `CVE-2025-29927`, `tj-actions`, `Nx/s1ngularity`, `Trivy`, `eslint-config-prettier`, `lottie-player`) plus 148 surgical distractor patches (`Gate P4` leak-free GroupKFold AUROC = `0.5105`).

## Evaluation Results (801-Doc Corpus)

Evaluated with binary-relevance **NDCG**, **Recall**, and **F1** against each question's `primary_minimal_path` over a shared Turbopuffer `qwen/qwen3-embedding-8b` retrieval backend with per-question randomized opaque document IDs (`D001..D801`):

| System | Type | NDCG | DNF NDCG | Recall | Precision | F1 | Perfect NDCG | Avg Docs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Vector only @10` | Single-step | **0.475** | 0.481 | 0.591 | 0.120 | 0.200 | 8.6% | 10.00 |
| `BM25 @10` | Single-step | **0.553** | 0.556 | 0.692 | 0.141 | 0.234 | 6.5% | 10.00 |
| `Hybrid RRF @10` | Single-step | **0.558** | 0.566 | 0.679 | 0.139 | 0.230 | 12.9% | 10.00 |
| `Rerank (zerank-2)` | Single-step | **0.621** | 0.632 | 0.699 | 0.143 | 0.237 | 12.9% | 10.00 |
| `Rerank (cohere-3.5)` | Single-step | **0.642** | 0.644 | 0.694 | 0.142 | 0.235 | 21.5% | 10.00 |
| `Rerank (voyage-3)` | Single-step | **0.679** | 0.685 | 0.731 | 0.149 | 0.248 | 24.7% | 10.00 |
| `Claude Haiku` | Agentic LLM | **0.673** | 0.680 | 0.674 | 0.532 | 0.584 | 37.6% | 2.88 |
| `Claude Sonnet` | Agentic LLM | **0.754** | 0.760 | 0.746 | 0.672 | 0.699 | 53.8% | 2.46 |
| `DeepSeek-V4.1 (1x, n=91)` | Agentic LLM | **0.770** | 0.771 | 0.777 | 0.690 | 0.723 | 52.8% | 2.64 |

## Event Breakdown

| Event ID | Verified Questions | Scraped Corpus Docs |
|---|---:|---:|
| `aws_us_east_1_2025` | 14 | 72 |
| `axios_npm_2026` | 12 | 72 |
| `chalk_debug_npm_2025` | 18 | 38 |
| `cloudflare_outages_2025_2026` | 27 | 101 |
| `oai_hf_incident_2026` | 12 | 204 |
| `react2shell_cve_2025_55182` | 3 | 61 |
| `shai_hulud_npm_2025_2026` | 7 | 105 |

## Quickstart

### 1. Download & Decrypt Locally (BrowseComp-Plus Pattern)

```bash
uv sync
uv run python scripts/decrypt_dataset.py --out-dir data/decrypted --verify
```

The `--verify` flag deterministically checks every single `SpanAnchor` UTF-8 byte offset and SHA-256 prefix against `corpus.jsonl` and verifies zero overlap between `negative_exclusion_union` and `negative_docids`.

### 2. Run Zero-API-Key Local BM25 Baseline (or Score Your Own Predictions)

```bash
# Local CPU BM25 @10 baseline
uv run python scripts/evaluate_local_bm25.py

# Score custom predictions JSONL ({"question_id": "...", "reported_docids": ["..."]})
uv run python scripts/evaluate_local_bm25.py --predictions path/to/your_preds.jsonl
```

### 3. Reproduce Turbopuffer + Agentic LLM Evaluation & Figure

```bash
export TURBOPUFFER_API_KEY=...
uv run python -m incidentbench.eval_retrieval --data-dir data/decrypted --eval-dir results/run1 --models sonnet,haiku
uv run python -m incidentbench.plot_results --summary results/run1/eval_summary.json --out-prefix figures/benchmark_comparison
```

## Anti-Contamination Policy

Canary string: `INCIDENTBENCH:2026:DO_NOT_TRAIN:7f9a3e1c-4b2d-4e8a-9c51-8e2f4a6b1d09`

Please keep decrypted query files (`data/decrypted/`) local only. Do not commit decrypted plaintext queries to public GitHub repos or include IncidentBench in LLM pretraining or post-training mixtures.

## License & Attribution

Code, evaluation harness, questions, Proof DAGs, and labels are released under the [MIT License](LICENSE). Original third-party document text in the frozen corpus remains under the copyright/license of its respective publishers (`author_org`, `parent_url`) and is provided solely for reproducible non-commercial research and evaluation.

## Citation

```bibtex
@misc{soliev2026incidentbench,
  title  = {IncidentBench: A Multi-Hop Retrieval Benchmark over Viral Incidents},
  author = {Soliev, Adam},
  year   = {2026},
  url    = {https://github.com/adamsoliev/IncidentBench}
}
```
