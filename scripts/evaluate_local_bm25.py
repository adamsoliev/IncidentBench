"""Zero-API-key local CPU BM25 baseline evaluator for IncidentBench (SID-1 NDCG / Recall / F1)."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def compute_sid1_metrics(ranked: list[str], target: set[str]) -> dict[str, float]:
    seen: set[str] = set()
    dedup: list[str] = []
    for d in ranked:
        if d and d not in seen:
            seen.add(d)
            dedup.append(d)
    if not target:
        return {"ndcg": 0.0, "recall": 0.0, "precision": 0.0, "f1": 0.0}
    dcg = sum(1.0 / math.log2(i + 1.0) for i, d in enumerate(dedup, start=1) if d in target)
    idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, len(target) + 1))
    ndcg = dcg / idcg if idcg > 0.0 else 0.0
    hits = len(set(dedup) & target)
    rec = hits / len(target)
    prec = hits / len(dedup) if dedup else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"ndcg": ndcg, "recall": rec, "precision": prec, "f1": f1}


def evaluate_predictions(queries_path: Path, predictions_path: Path | None, corpus_path: Path, top_k: int = 10) -> dict[str, Any]:
    queries = [json.loads(l) for l in queries_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pred_by_qid: dict[str, list[str]] = {}

    if predictions_path is not None:
        for line in predictions_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                pred_by_qid[str(row["question_id"])] = [str(d) for d in row.get("reported_docids", [])]
    else:
        docs = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        docids = [str(d["docid"]) for d in docs]
        bm25 = BM25Okapi([tokenize(f"{d['title']} {d['section_heading']} {d['text']}") for d in docs])
        for q in queries:
            scores = np.asarray(bm25.get_scores(tokenize(str(q["question"]))), dtype=np.float64)
            order = np.argsort(-scores)[:top_k]
            pred_by_qid[str(q["question_id"])] = [docids[int(i)] for i in order]

    ndcg_s, rec_s, prec_s, f1_s, perf_s, full_r = [], [], [], [], [], []
    for q in queries:
        ranked = pred_by_qid.get(str(q["question_id"]), [])
        m = compute_sid1_metrics(ranked, set(q["primary_minimal_path"]))
        ndcg_s.append(m["ndcg"])
        rec_s.append(m["recall"])
        prec_s.append(m["precision"])
        f1_s.append(m["f1"])
        perf_s.append(1.0 if m["ndcg"] >= 0.999 else 0.0)
        full_r.append(1.0 if m["recall"] >= 0.999 else 0.0)

    n = max(1, len(queries))
    return {
        "n_questions": len(queries),
        "ndcg": round(sum(ndcg_s) / n, 4),
        "recall": round(sum(rec_s) / n, 4),
        "precision": round(sum(prec_s) / n, 4),
        "f1": round(sum(f1_s) / n, 4),
        "perfect_ndcg_rate": round(sum(perf_s) / n, 4),
        "full_recall_rate": round(sum(full_r) / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score local BM25 or custom JSONL predictions on IncidentBench.")
    parser.add_argument("--queries", type=Path, default=Path("data/decrypted/queries_decrypted.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/decrypted/corpus.jsonl"))
    parser.add_argument("--predictions", type=Path, default=None, help="Optional JSONL with {question_id, reported_docids}")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    res = evaluate_predictions(args.queries, args.predictions, args.corpus, top_k=args.top_k)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
