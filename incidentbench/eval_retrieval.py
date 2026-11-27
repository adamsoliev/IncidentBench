"""SID-1 retrieval evaluation suite for the IncidentBench multi-hop dataset via Turbopuffer.

Shared Pareto-frontier backend (Turbopuffer native):
- Dense Vector: `qwen/qwen3-embedding-8b`
- Sparse Lexical: Turbopuffer native BM25
- Cross-Encoder Reranker: `zeroentropy/zerank-2` (Vector @30 -> Rerank @10)

Evaluates 4 single-step retrieval baselines (`BM25 @10`, `Vector only @10`, `Hybrid RRF @10`,
`Rerank @10`) and 4 multi-turn agentic LLMs (`DeepSeek-V4.1-Flash`, `Claude Haiku`,
`Claude Sonnet`, `Claude Opus`) over the exact same shared vector backend with per-question
obfuscated doc IDs (`D001..D590`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import httpx
from turbopuffer import AsyncTurbopuffer

from incidentbench.llm import DEEPSEEK_API_URL, DEEPSEEK_MODEL_ID, extract_json_object
from incidentbench.schemas import CorpusDocument, VerifiedDatasetItem

TPUF_REGION = "gcp-us-central1"
TPUF_NAMESPACE = "incidentbench-qwen3-8b"
EMBED_MODEL_NAME = "qwen/qwen3-embedding-8b"
RERANK_MODEL_NAME = "zeroentropy/zerank-2"


# ---------------------------------------------------------------------------
# Exact SID-1 binary-relevance retrieval metrics (NDCG, Recall, Precision, F1)
# ---------------------------------------------------------------------------

def deduplicate_ranked(docids: list[str]) -> list[str]:
    """Deduplicate a ranked docid list while preserving first-seen rank order."""
    seen: set[str] = set()
    out: list[str] = []
    for d in docids:
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out


def compute_sid1_metrics(ranked_docids: list[str], target_docids: set[str]) -> dict[str, float]:
    """Compute exact SID-1 binary-relevance NDCG, Recall, Precision, and F1."""
    dedup = deduplicate_ranked(ranked_docids)
    if not target_docids:
        return {"ndcg": 0.0, "recall": 0.0, "precision": 0.0, "f1": 0.0}
    dcg = 0.0
    for rank_idx, docid in enumerate(dedup, start=1):
        if docid in target_docids:
            dcg += 1.0 / math.log2(rank_idx + 1.0)
    idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, len(target_docids) + 1))
    ndcg = dcg / idcg if idcg > 0.0 else 0.0

    hits = len(set(dedup) & target_docids)
    recall = hits / len(target_docids)
    precision = hits / len(dedup) if dedup else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return {
        "ndcg": ndcg,
        "recall": recall,
        "precision": precision,
        "f1": f1,
    }


def score_item_metrics(ranked_docids: list[str], item: VerifiedDatasetItem) -> dict[str, float]:
    """Compute strict P_1 metrics AND DNF-exact metrics (max over P_1 and alternate_minimal_paths)."""
    strict = compute_sid1_metrics(ranked_docids, set(item.primary_minimal_path))
    all_paths = [set(item.primary_minimal_path)] + [set(p) for p in item.alternate_minimal_paths if p]
    best_dnf = strict
    for path_set in all_paths[1:]:
        cand = compute_sid1_metrics(ranked_docids, path_set)
        if cand["ndcg"] > best_dnf["ndcg"]:
            best_dnf = cand
    return {
        "ndcg": strict["ndcg"],
        "recall": strict["recall"],
        "precision": strict["precision"],
        "f1": strict["f1"],
        "dnf_ndcg": best_dnf["ndcg"],
        "dnf_recall": best_dnf["recall"],
        "dnf_f1": best_dnf["f1"],
        "num_reported": float(len(deduplicate_ranked(ranked_docids))),
    }


def aggregate_metrics(per_item: list[dict[str, Any]]) -> dict[str, float]:
    """Average retrieval metrics across all evaluated questions."""
    n = max(1, len(per_item))
    keys = ("ndcg", "recall", "precision", "f1", "dnf_ndcg", "dnf_recall", "dnf_f1", "num_reported")
    summary: dict[str, float] = {"n_questions": float(len(per_item))}
    for k in keys:
        summary[k] = round(sum(float(row["metrics"][k]) for row in per_item) / n, 4)
    summary["perfect_ndcg_rate"] = round(
        sum(1.0 for row in per_item if float(row["metrics"]["ndcg"]) >= 0.999) / n,
        4,
    )
    summary["full_recall_rate"] = round(
        sum(1.0 for row in per_item if float(row["metrics"]["recall"]) >= 0.999) / n,
        4,
    )
    return summary


# ---------------------------------------------------------------------------
# Shared Turbopuffer Native Backend (qwen/qwen3-embedding-8b + BM25 + zerank-2)
# ---------------------------------------------------------------------------

class TurbopufferBackend:
    """Async Turbopuffer retrieval backend supporting native Qwen3-8B ANN, BM25, RRF, and zerank-2."""

    def __init__(
        self,
        docs: list[CorpusDocument],
        api_key: str,
        namespace_name: str = TPUF_NAMESPACE,
        region: str = TPUF_REGION,
        max_concurrency: int = 16,
    ) -> None:
        self.docs = docs
        self.doc_by_id: dict[str, CorpusDocument] = {d.docid: d for d in docs}
        self._idx_to_docid: dict[int, str] = {idx: d.docid for idx, d in enumerate(docs, start=1)}
        self._namespace_name = namespace_name
        self._client = AsyncTurbopuffer(api_key=api_key, region=region)
        self._ns = self._client.namespace(namespace_name)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._vec_cache: dict[tuple[str, int], list[tuple[str, float]]] = {}

    async def aclose(self) -> None:
        await self._client.close()

    async def ensure_indexed(self, force_reindex: bool = False) -> None:
        """Upsert all corpus docs with native Qwen3-Embedding-8B + BM25 FTS if not already indexed."""
        if not force_reindex:
            try:
                meta = await self._ns.metadata()
                if getattr(meta, "approx_row_count", 0) == len(self.docs):
                    print(
                        f"[Turbopuffer] Reusing indexed namespace '{self._namespace_name}' ({len(self.docs)} docs, {EMBED_MODEL_NAME})",
                        flush=True,
                    )
                    return
            except Exception:
                pass

        print(
            f"[Turbopuffer] Indexing {len(self.docs)} docs into '{self._namespace_name}' with native {EMBED_MODEL_NAME} + BM25...",
            flush=True,
        )
        rows: list[Any] = [
            {
                "id": idx,
                "docid": d.docid,
                "text": f"{d.title}\n{d.section_heading}\n{d.text}"[:8000],
                "event_id": d.event_id,
                "source_tier": d.source_tier,
            }
            for idx, d in enumerate(self.docs, start=1)
        ]
        schema: dict[str, Any] = {
            "text": {
                "type": "string",
                "full_text_search": True,
                "embed": EMBED_MODEL_NAME,
            }
        }
        # Batch writes cleanly in chunks of 100 rows so server-side 8B embedding stays fast
        batch_size = 100
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            await self._ns.write(
                upsert_rows=batch,
                distance_metric="cosine_distance",
                schema=schema,
            )
            print(f"  [Turbopuffer] Indexed {min(start + batch_size, len(rows))}/{len(rows)} docs", flush=True)

    async def search_vector(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Native Qwen3-Embedding-8B cosine ANN search with in-memory memoization."""
        key = (query.strip(), int(top_k))
        if key in self._vec_cache:
            return self._vec_cache[key]
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                async with self._sem:
                    resp = await self._ns.query(
                        rank_by=("text", "ANN", ("Embed", query.strip()[:2000])),
                        top_k=int(top_k),
                    )
                hits = [
                    (self._idx_to_docid[int(row.id)], round(1.0 - float(getattr(row, "$dist", 0.0) or 0.0), 4))
                    for row in (resp.rows or [])
                    if int(row.id) in self._idx_to_docid
                ]
                self._vec_cache[key] = hits
                return hits
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(min(10.0, 1.0 * (2**attempt)))
        raise RuntimeError(f"Turbopuffer search_vector failed: {last_err}")

    async def search_bm25(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Native Turbopuffer BM25 full-text search."""
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                async with self._sem:
                    resp = await self._ns.query(
                        rank_by=("text", "BM25", query.strip()[:1000]),
                        top_k=int(top_k),
                    )
                return [
                    (self._idx_to_docid[int(row.id)], round(float(getattr(row, "$dist", 0.0) or 0.0), 4))
                    for row in (resp.rows or [])
                    if int(row.id) in self._idx_to_docid
                ]
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(min(10.0, 1.0 * (2**attempt)))
        raise RuntimeError(f"Turbopuffer search_bm25 failed: {last_err}")

    async def search_vector_rerank(
        self,
        query: str,
        first_stage_k: int = 30,
        final_k: int = 10,
        rerank_model: str = RERANK_MODEL_NAME,
    ) -> list[tuple[str, float]]:
        """Native Qwen3-8B Vector @30 -> native zerank-2 cross-encoder Rerank @10."""
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                async with self._sem:
                    resp = await self._ns.query(
                        rank_by=("text", "ANN", ("Embed", query.strip()[:2000])),
                        limit=int(first_stage_k),
                        include_attributes=["text"],
                        rerank_by={
                            "model": rerank_model,
                            "attribute": "text",
                            "query": query.strip()[:1500],
                        },
                    )
                hits = [
                    (self._idx_to_docid[int(row.id)], round(float(getattr(row, "$dist", 0.0) or 0.0), 4))
                    for row in (resp.rows or [])
                    if int(row.id) in self._idx_to_docid
                ]
                return hits[:final_k]
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(min(12.0, 1.5 * (2**attempt)))
        raise RuntimeError(f"Turbopuffer search_vector_rerank failed: {last_err}")


# ---------------------------------------------------------------------------
# Per-Question Obfuscated SID-1 Retrieval Environment
# ---------------------------------------------------------------------------

class ObfuscatedRetrievalEnv:
    """Leak-free per-question retrieval environment with opaque randomized doc IDs (D001..D590)."""

    def __init__(self, backend: TurbopufferBackend, seed_str: str) -> None:
        self.backend = backend
        rng = random.Random(seed_str)
        docids = [d.docid for d in backend.docs]
        perm = list(docids)
        rng.shuffle(perm)
        self.real_to_opaque: dict[str, str] = {real_id: f"D{idx:03d}" for idx, real_id in enumerate(perm, start=1)}
        self.opaque_to_real: dict[str, str] = {v: k for k, v in self.real_to_opaque.items()}
        self.search_calls: int = 0
        self.read_calls: int = 0

    async def tool_search(self, query: str, top_k: int = 10, snippet_chars: int = 320) -> str:
        self.search_calls += 1
        k = max(1, min(15, int(top_k)))
        hits = await self.backend.search_vector(query, top_k=k)
        results: list[dict[str, Any]] = []
        for real_id, score in hits:
            doc = self.backend.doc_by_id[real_id]
            snippet = doc.text[:snippet_chars].replace("\n", " ")
            results.append(
                {
                    "doc_id": self.real_to_opaque[real_id],
                    "score": score,
                    "title": doc.title[:120],
                    "section": doc.section_heading[:120],
                    "snippet": snippet,
                }
            )
        return json.dumps({"results": results}, ensure_ascii=False)

    def tool_read(self, doc_id: str, max_chars: int = 6200) -> str:
        self.read_calls += 1
        real_id = self.opaque_to_real.get(doc_id.strip())
        if real_id is None:
            return json.dumps({"error": f"Unknown doc_id: {doc_id}"})
        doc = self.backend.doc_by_id[real_id]
        return json.dumps(
            {
                "doc_id": doc_id.strip(),
                "author_org": doc.author_org,
                "published_at": doc.published_at,
                "title": doc.title,
                "section": doc.section_heading,
                "text": doc.text[:max_chars],
            },
            ensure_ascii=False,
        )

    def decode_reported(self, opaque_ids: list[str]) -> list[str]:
        decoded: list[str] = []
        for oid in opaque_ids:
            real_id = self.opaque_to_real.get(str(oid).strip())
            if real_id is not None:
                decoded.append(real_id)
        return deduplicate_ranked(decoded)


AGENTIC_SYSTEM_PROMPT = """You are an expert multi-hop retrieval agent operating over a closed document corpus.
Your goal is to find and report the EXACT necessary-and-sufficient set of documents needed to answer the user's question completely and accurately.

You have three tools:
1. `search(query, top_k=10)`: Semantic vector search over the corpus. Returns opaque `doc_id`s (`D001`, ...), titles, section headings, and short snippets. You may issue multiple `search` calls in a single turn to explore different parts/parties of a multi-hop question.
2. `read(doc_id)`: Reads the full text and metadata of one opaque `doc_id`. Always read promising documents to verify they contain the exact facts, numbers, dates, or mechanisms asked for (watch out for near-duplicate commentary, early rumors, or partial-constraint distractors).
3. `report(doc_ids)`: Finishes the task and submits your final ordered list of `doc_id`s, ranked MOST relevant first.

Scoring rules (SID-1 benchmark):
- Evaluated by NDCG, Recall, and F1 over the exact necessary-and-sufficient target documents (typically 2 to 4 documents from distinct primary/auditor sources).
- Missing a required document hurts Recall and NDCG heavily.
- Reporting irrelevant distractors, rumors, or redundant commentary hurts Precision, F1, and NDCG.
- Call `report(doc_ids)` as soon as you have verified all required documents."""


# ---------------------------------------------------------------------------
# Agentic Runner 1: DeepSeek-V4.1-Flash (Native OpenAI Tool Calling)
# ---------------------------------------------------------------------------

DEEPSEEK_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Semantic vector search over the corpus. Returns top_k opaque doc_ids with titles, sections, and short snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Focused search query"},
                    "top_k": {"type": "integer", "description": "Number of hits (1-15, default 10)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the full text and metadata of one opaque doc_id (e.g. 'D042').",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Opaque doc_id from search results"},
                },
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "report",
            "description": "Submit the final ordered list of necessary-and-sufficient doc_ids (most relevant first) and finish.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered list of opaque doc_ids answering the question",
                    }
                },
                "required": ["doc_ids"],
            },
        },
    },
]


async def run_agentic_deepseek(
    items: list[VerifiedDatasetItem],
    backend: TurbopufferBackend,
    deepseek_api_key: str,
    display_name: str = "DeepSeek-V4.1-Flash (1x)",
    max_turns: int = 8,
    max_concurrency: int = 16,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
    seed_prefix: str = "ds1x",
    checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run multi-turn agentic retrieval with DeepSeek-V4.1-Flash over the shared Turbopuffer backend."""
    cached: dict[str, dict[str, Any]] = {}
    if checkpoint_path and checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached[row["question_id"]] = row

    sem = asyncio.Semaphore(max_concurrency)
    file_lock = asyncio.Lock()
    done_n = len(cached)
    total_n = len(items)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=15.0),
        limits=httpx.Limits(max_connections=max_concurrency + 8),
        headers={"Authorization": f"Bearer {deepseek_api_key}", "Content-Type": "application/json"},
    ) as client:

        async def solve_one(item: VerifiedDatasetItem) -> dict[str, Any]:
            nonlocal done_n
            if item.question_id in cached:
                return cached[item.question_id]
            t0 = time.monotonic()
            env = ObfuscatedRetrievalEnv(backend, seed_str=f"{seed_prefix}:{item.question_id}")
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": AGENTIC_SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {item.question}"},
            ]
            reported_opaque: list[str] = []
            seen_opaque_order: list[str] = []
            turns_used = 0
            prompt_tokens = 0
            completion_tokens = 0
            used_fallback = False

            for turn in range(max_turns):
                turns_used = turn + 1
                is_last = turn == max_turns - 1
                if is_last:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Final turn: call `report(doc_ids)` immediately with your best ordered list of necessary-and-sufficient doc_ids.",
                        }
                    )
                # DeepSeek thinking mode rejects forced named tool_choice; restrict tools list to [report] on final turn instead!
                payload: dict[str, Any] = {
                    "model": DEEPSEEK_MODEL_ID,
                    "messages": messages,
                    "tools": [DEEPSEEK_TOOLS[2]] if is_last else DEEPSEEK_TOOLS,
                    "temperature": temperature,
                    "max_tokens": 3072 if reasoning_effort == "high" else 2048,
                    "reasoning_effort": reasoning_effort,
                }

                body: dict[str, Any] | None = None
                for attempt in range(4):
                    try:
                        async with sem:
                            resp = await client.post(DEEPSEEK_API_URL, json=payload)
                        if resp.status_code == 402:
                            raise RuntimeError(f"DeepSeek 402 Insufficient Balance: {resp.text[:200]}")
                        if resp.status_code in (429, 500, 502, 503, 504):
                            await asyncio.sleep(min(15.0, 1.5 * (2**attempt)))
                            continue
                        resp.raise_for_status()
                        body = resp.json()
                        break
                    except Exception as exc:
                        if "402" in str(exc):
                            raise
                        await asyncio.sleep(min(12.0, 1.2 * (2**attempt)))

                if body is None:
                    break
                usage = body.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)
                msg = body["choices"][0]["message"]
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                tool_calls = msg.get("tool_calls") or []
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                messages.append(assistant_msg)

                if not tool_calls:
                    messages.append(
                        {"role": "user", "content": "Use `search`, `read`, or `report` tool calls to finish."}
                    )
                    continue

                finished = False
                for tc in tool_calls:
                    fn_name = tc.get("function", {}).get("name", "")
                    raw_args = tc.get("function", {}).get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        args = {}
                    if fn_name == "search":
                        out = await env.tool_search(str(args.get("query") or item.question), int(args.get("top_k") or 10))
                        for r_obj in json.loads(out).get("results", []):
                            seen_opaque_order.append(str(r_obj["doc_id"]))
                    elif fn_name == "read":
                        did = str(args.get("doc_id") or "")
                        seen_opaque_order.append(did)
                        out = env.tool_read(did)
                    elif fn_name == "report":
                        raw_ids = args.get("doc_ids") or []
                        reported_opaque = [str(x) for x in raw_ids if str(x).strip()]
                        out = json.dumps({"status": "recorded", "count": len(reported_opaque)})
                        finished = True
                    else:
                        out = json.dumps({"error": f"Unknown tool: {fn_name}"})
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})

                if finished:
                    break

            real_reported = env.decode_reported(reported_opaque)
            if not real_reported and seen_opaque_order:
                used_fallback = True
                real_reported = env.decode_reported(seen_opaque_order)[:5]
            row = {
                "question_id": item.question_id,
                "event_id": item.event_id,
                "reported_docids": real_reported,
                "metrics": score_item_metrics(real_reported, item),
                "turns": turns_used,
                "search_calls": env.search_calls,
                "read_calls": env.read_calls,
                "used_fallback": used_fallback,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            if checkpoint_path:
                async with file_lock:
                    with checkpoint_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row) + "\n")
                    done_n += 1
                    if done_n % 15 == 0 or done_n == total_n:
                        print(f"  [{display_name}] {done_n}/{total_n} evaluated", flush=True)
            return row

        return await asyncio.gather(*[solve_one(it) for it in items])


def fuse_rollouts_rrf(
    items: list[VerifiedDatasetItem],
    rollout_lists: list[list[dict[str, Any]]],
    k_rrf: float = 60.0,
) -> list[dict[str, Any]]:
    """Fuse N independent agentic rollouts via Reciprocal Rank Fusion (exact SID-1 4x RRF protocol)."""
    by_qid: list[dict[str, dict[str, Any]]] = [
        {r["question_id"]: r for r in rows} for rows in rollout_lists
    ]
    fused_rows: list[dict[str, Any]] = []
    for item in items:
        rrf_scores: dict[str, float] = {}
        turns_vals: list[float] = []
        search_vals: list[float] = []
        read_vals: list[float] = []
        for lookup in by_qid:
            row = lookup.get(item.question_id)
            if row is None:
                continue
            turns_vals.append(float(row.get("turns", 0)))
            search_vals.append(float(row.get("search_calls", 0)))
            read_vals.append(float(row.get("read_calls", 0)))
            for rank, docid in enumerate(row.get("reported_docids") or [], start=1):
                rrf_scores[docid] = rrf_scores.get(docid, 0.0) + 1.0 / (k_rrf + rank)
        fused_docids = [d for d, _ in sorted(rrf_scores.items(), key=lambda kv: -kv[1])]
        fused_rows.append(
            {
                "question_id": item.question_id,
                "event_id": item.event_id,
                "reported_docids": fused_docids,
                "metrics": score_item_metrics(fused_docids, item),
                "turns": round(sum(turns_vals) / max(1, len(turns_vals)), 2),
                "search_calls": round(sum(search_vals) / max(1, len(search_vals)), 2),
                "read_calls": round(sum(read_vals) / max(1, len(read_vals)), 2),
            }
        )
    return fused_rows


# ---------------------------------------------------------------------------
# Agentic Runner 2: Claude Code Subscription (haiku / sonnet / opus, --tools "")
# ---------------------------------------------------------------------------

CLAUDE_JSON_TOOL_PROTOCOL = """You are an expert multi-hop retrieval agent operating over a closed document corpus.
You have NO built-in tools; instead you MUST respond with ONLY a single strict JSON object specifying your next retrieval tool calls OR your final report.

Available JSON actions:
1. Issue 1 to 4 parallel tool calls in one turn:
   {"actions": [{"tool": "search", "query": "focused query", "top_k": 10}, {"tool": "read", "doc_id": "D042"}]}
   - `search(query, top_k=10)` runs semantic vector search over the corpus and returns opaque `doc_id`s (`D001`, ...), titles, sections, and 320-char snippets.
   - `read(doc_id)` returns the full document text and metadata (`author_org`, `published_at`, `title`, `section`, `text`).
2. Finish and submit your ordered ranked list of necessary-and-sufficient target documents (most relevant first):
   {"report": ["D012", "D089"]}

Scoring rules (SID-1 benchmark):
- Evaluated by NDCG, Recall, and F1 over the exact necessary-and-sufficient target documents (typically 2 to 4 documents from distinct primary/auditor sources).
- CRITICAL: You MUST call `read(doc_id)` on your top candidate documents BEFORE calling `report` so you verify the exact incident date, numbers, and mechanisms (never guess from 320-char search snippets, because the corpus contains many same-vendor sibling incidents from other dates!).
- Output ONLY valid JSON with zero prose or markdown fences."""


async def call_claude_subscription_json(
    prompt: str,
    model_alias: str,
    sem: asyncio.Semaphore,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Call `claude -p` sandboxed with `--tools ""` on the user's Claude Code subscription ($0 API)."""
    child_env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    last_err = ""
    for attempt in range(2):
        async with sem:
            proc = await asyncio.create_subprocess_exec(
                "claude",
                "-p",
                "--model",
                model_alias,
                "--max-turns",
                "1",
                "--output-format",
                "text",
                "--tools",
                "",
                "--no-session-persistence",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=child_env,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(input=prompt.encode("utf-8")),
                    timeout=timeout_s,
                )
            except TimeoutError:
                proc.kill()
                await proc.wait()
                last_err = f"timeout after {timeout_s}s"
                continue
            out_txt = stdout_b.decode("utf-8", errors="replace").strip()
            err_txt = stderr_b.decode("utf-8", errors="replace").strip()
            combined_low = (out_txt + " " + err_txt).lower()
            if "hit your" in combined_low and "limit" in combined_low:
                raise RuntimeError(f"Claude subscription quota limit reached: {out_txt or err_txt}")
            if proc.returncode == 0 and out_txt:
                try:
                    parsed = extract_json_object(out_txt)
                    if isinstance(parsed, dict):
                        return parsed
                except Exception as exc:
                    last_err = f"json parse error: {exc} | {out_txt[:150]}"
            else:
                last_err = f"rc={proc.returncode} err={err_txt[:150]}"
        await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Claude ({model_alias}) failed: {last_err}")


async def run_agentic_claude(
    items: list[VerifiedDatasetItem],
    backend: TurbopufferBackend,
    model_alias: str,
    display_name: str,
    max_turns: int = 5,
    max_concurrency: int = 3,
    checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run multi-turn sandboxed agentic retrieval via Claude Code subscription ($0 paid API)."""
    cached: dict[str, dict[str, Any]] = {}
    if checkpoint_path and checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached[row["question_id"]] = row

    sem = asyncio.Semaphore(max_concurrency)
    file_lock = asyncio.Lock()
    done_n = len(cached)
    total_n = len(items)

    async def solve_one(item: VerifiedDatasetItem) -> dict[str, Any]:
        nonlocal done_n
        if item.question_id in cached:
            return cached[item.question_id]
        t0 = time.monotonic()
        env = ObfuscatedRetrievalEnv(backend, seed_str=f"claude-{model_alias}:{item.question_id}")
        transcript_blocks: list[str] = []
        reported_opaque: list[str] = []
        seen_opaque_order: list[str] = []
        turns_used = 0

        for turn in range(max_turns):
            turns_used = turn + 1
            is_last = turn == max_turns - 1
            history_str = "\n\n".join(transcript_blocks)[-28000:] if transcript_blocks else "(No tool calls made yet.)"
            turn_instruction = (
                "FINAL TURN: You MUST output {\"report\": [\"D...\", ...]} now with your best ordered list of necessary-and-sufficient doc_ids."
                if is_last
                else f"Turn {turn + 1}/{max_turns}: Output either {{\"actions\": [...]}} (up to 4 parallel search/read calls) OR {{\"report\": [...]}} if you already verified every required document."
            )
            prompt = (
                f"{CLAUDE_JSON_TOOL_PROTOCOL}\n\n"
                f"QUESTION: {item.question}\n\n"
                f"TOOL OBSERVATION HISTORY:\n{history_str}\n\n"
                f"{turn_instruction}"
            )
            try:
                parsed = await call_claude_subscription_json(prompt, model_alias=model_alias, sem=sem)
            except Exception as exc:
                if "quota limit" in str(exc).lower():
                    raise
                break

            if "report" in parsed and isinstance(parsed["report"], list):
                reported_opaque = [str(x) for x in parsed["report"] if str(x).strip()]
                break

            actions = parsed.get("actions") or []
            if not isinstance(actions, list) or not actions:
                if "doc_ids" in parsed and isinstance(parsed["doc_ids"], list):
                    reported_opaque = [str(x) for x in parsed["doc_ids"] if str(x).strip()]
                    break
                continue

            obs_lines: list[str] = [f"--- Turn {turn + 1} Results ---"]
            finished = False
            for act in actions[:4]:
                if not isinstance(act, dict):
                    continue
                tool = str(act.get("tool") or "").lower()
                if tool == "search":
                    q_str = str(act.get("query") or item.question)
                    k_val = min(8, int(act.get("top_k") or 8))
                    out = await env.tool_search(q_str, top_k=k_val, snippet_chars=240)
                    for r_obj in json.loads(out).get("results", []):
                        seen_opaque_order.append(str(r_obj["doc_id"]))
                    obs_lines.append(f"search(query={q_str!r}, top_k={k_val}) -> {out}")
                elif tool == "read":
                    did = str(act.get("doc_id") or "")
                    seen_opaque_order.append(did)
                    out = env.tool_read(did, max_chars=4200)
                    obs_lines.append(f"read(doc_id={did!r}) -> {out}")
                elif tool == "report":
                    raw_ids = act.get("doc_ids") or []
                    reported_opaque = [str(x) for x in raw_ids if str(x).strip()]
                    finished = True
                    break
            transcript_blocks.append("\n".join(obs_lines))
            if finished:
                break

        used_fallback = False
        real_reported = env.decode_reported(reported_opaque)
        if not real_reported and seen_opaque_order:
            used_fallback = True
            real_reported = env.decode_reported(seen_opaque_order)[:5]
        row = {
            "question_id": item.question_id,
            "event_id": item.event_id,
            "reported_docids": real_reported,
            "metrics": score_item_metrics(real_reported, item),
            "turns": turns_used,
            "search_calls": env.search_calls,
            "read_calls": env.read_calls,
            "used_fallback": used_fallback,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        if checkpoint_path:
            async with file_lock:
                with checkpoint_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                done_n += 1
                if done_n % 15 == 0 or done_n == total_n:
                    print(f"  [{display_name}] {done_n}/{total_n} evaluated", flush=True)
        return row

    return await asyncio.gather(*[solve_one(it) for it in items])


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

async def run_evaluation(
    data_dir: Path,
    eval_dir: Path,
    models_to_run: list[str],
    max_questions: int = 0,
    force_reindex: bool = False,
    namespace_name: str = TPUF_NAMESPACE,
) -> dict[str, Any]:
    """Run all Turbopuffer single-step baselines + agentic LLM baselines concurrently."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    tpuf_key = os.environ.get("TURBOPUFFER_API_KEY", "")
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not tpuf_key:
        raise RuntimeError("TURBOPUFFER_API_KEY is required")

    docs = [
        CorpusDocument.model_validate_json(line)
        for line in (data_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    items = [
        VerifiedDatasetItem.model_validate_json(line)
        for line in (data_dir / "queries_decrypted.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_questions > 0:
        items = items[:max_questions]

    print(f"[Eval] Loaded {len(docs)} corpus docs and {len(items)} verified multi-hop questions", flush=True)
    t0 = time.monotonic()

    backend = TurbopufferBackend(docs=docs, api_key=tpuf_key, namespace_name=namespace_name, max_concurrency=16)
    try:
        await backend.ensure_indexed(force_reindex=force_reindex)

        # 1. Parallel Turbopuffer Single-Step Baselines: BM25, Qwen3-8B Vector, Hybrid RRF, + 3 Pareto Rerankers
        print(
            f"[Eval] Running 6 single-step Turbopuffer baselines in parallel "
            f"(BM25, {EMBED_MODEL_NAME}, Hybrid RRF, zerank-2, cohere/rerank-v3.5, voyage/rerank-3)...",
            flush=True,
        )

        async def eval_single_step(item: VerifiedDatasetItem) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
            bm25_hits, vec_hits, zr_hits, coh_hits, voy_hits = await asyncio.gather(
                backend.search_bm25(item.question, top_k=30),
                backend.search_vector(item.question, top_k=30),
                backend.search_vector_rerank(item.question, 30, 10, "zeroentropy/zerank-2"),
                backend.search_vector_rerank(item.question, 30, 10, "cohere/rerank-v3.5"),
                backend.search_vector_rerank(item.question, 30, 10, "voyage/rerank-3"),
            )
            bm25_top30 = [d for d, _ in bm25_hits]
            vec_top30 = [d for d, _ in vec_hits]
            bm25_top10 = bm25_top30[:10]
            vec_top10 = vec_top30[:10]
            zr_top10 = [d for d, _ in zr_hits][:10]
            coh_top10 = [d for d, _ in coh_hits][:10]
            voy_top10 = [d for d, _ in voy_hits][:10]

            rrf_scores: dict[str, float] = {}
            for r, d in enumerate(bm25_top30, start=1):
                rrf_scores[d] = rrf_scores.get(d, 0.0) + 1.0 / (60.0 + r)
            for r, d in enumerate(vec_top30, start=1):
                rrf_scores[d] = rrf_scores.get(d, 0.0) + 1.0 / (60.0 + r)
            hybrid_top10 = [d for d, _ in sorted(rrf_scores.items(), key=lambda kv: -kv[1])[:10]]

            return (
                {"question_id": item.question_id, "event_id": item.event_id, "reported_docids": bm25_top10, "metrics": score_item_metrics(bm25_top10, item)},
                {"question_id": item.question_id, "event_id": item.event_id, "reported_docids": vec_top10, "metrics": score_item_metrics(vec_top10, item)},
                {"question_id": item.question_id, "event_id": item.event_id, "reported_docids": hybrid_top10, "metrics": score_item_metrics(hybrid_top10, item)},
                {"question_id": item.question_id, "event_id": item.event_id, "reported_docids": zr_top10, "metrics": score_item_metrics(zr_top10, item)},
                {"question_id": item.question_id, "event_id": item.event_id, "reported_docids": coh_top10, "metrics": score_item_metrics(coh_top10, item)},
                {"question_id": item.question_id, "event_id": item.event_id, "reported_docids": voy_top10, "metrics": score_item_metrics(voy_top10, item)},
            )

        single_outcomes = await asyncio.gather(*[eval_single_step(it) for it in items])
        bm25_rows = [o[0] for o in single_outcomes]
        vec_rows = [o[1] for o in single_outcomes]
        hybrid_rows = [o[2] for o in single_outcomes]
        rerank_zr_rows = [o[3] for o in single_outcomes]
        rerank_coh_rows = [o[4] for o in single_outcomes]
        rerank_voy_rows = [o[5] for o in single_outcomes]

        print("[Eval] Single-step Turbopuffer retrieval baselines:", flush=True)
        for label, rows in [
            ("BM25 @10", bm25_rows),
            ("Vector only @10", vec_rows),
            ("Hybrid RRF @10", hybrid_rows),
            ("Rerank (zerank-2) @10", rerank_zr_rows),
            ("Rerank (cohere-3.5) @10", rerank_coh_rows),
            ("Rerank (voyage-3) @10", rerank_voy_rows),
        ]:
            agg = aggregate_metrics(rows)
            print(
                f"  {label:24s} | NDCG={agg['ndcg']:.3f} Recall={agg['recall']:.3f} F1={agg['f1']:.3f} FullRecall={agg['full_recall_rate']:.3f}",
                flush=True,
            )

        # 2. Launch selected Agentic LLM baselines concurrently over the exact same Qwen3-8B Turbopuffer vector backend!
        agentic_tasks: dict[str, Any] = {}
        if "deepseek" in models_to_run and deepseek_key:
            agentic_tasks["deepseek_v4_1_flash_1x"] = run_agentic_deepseek(
                items=items,
                backend=backend,
                deepseek_api_key=deepseek_key,
                display_name="DeepSeek-V4.1-Flash (1x)",
                max_turns=8,
                max_concurrency=16,
                temperature=0.0,
                reasoning_effort="low",
                seed_prefix="ds1x",
                checkpoint_path=eval_dir / "preds_deepseek_1x.jsonl",
            )
        if "deepseek_high" in models_to_run and deepseek_key:
            agentic_tasks["deepseek_v4_1_flash_high"] = run_agentic_deepseek(
                items=items,
                backend=backend,
                deepseek_api_key=deepseek_key,
                display_name="DeepSeek-V4.1-Flash (high)",
                max_turns=8,
                max_concurrency=14,
                temperature=0.0,
                reasoning_effort="high",
                seed_prefix="dshigh",
                checkpoint_path=eval_dir / "preds_deepseek_high.jsonl",
            )
        if "deepseek_4x" in models_to_run and deepseek_key:
            for r_idx in range(1, 5):
                agentic_tasks[f"_ds_rrf_{r_idx}"] = run_agentic_deepseek(
                    items=items,
                    backend=backend,
                    deepseek_api_key=deepseek_key,
                    display_name=f"DeepSeek-4x rollout {r_idx}",
                    max_turns=8,
                    max_concurrency=12,
                    temperature=0.4,
                    reasoning_effort="low",
                    seed_prefix=f"ds4x_r{r_idx}",
                    checkpoint_path=eval_dir / f"preds_deepseek_4x_r{r_idx}.jsonl",
                )
        if "haiku" in models_to_run:
            agentic_tasks["claude_haiku"] = run_agentic_claude(
                items=items,
                backend=backend,
                model_alias="haiku",
                display_name="Claude Haiku",
                max_turns=4,
                max_concurrency=4,
                checkpoint_path=eval_dir / "preds_claude_haiku.jsonl",
            )
        if "sonnet" in models_to_run:
            agentic_tasks["claude_sonnet"] = run_agentic_claude(
                items=items,
                backend=backend,
                model_alias="sonnet",
                display_name="Claude Sonnet",
                max_turns=4,
                max_concurrency=4,
                checkpoint_path=eval_dir / "preds_claude_sonnet.jsonl",
            )
        if "opus" in models_to_run:
            agentic_tasks["claude_opus"] = run_agentic_claude(
                items=items,
                backend=backend,
                model_alias="opus",
                display_name="Claude Opus",
                max_turns=5,
                max_concurrency=2,
                checkpoint_path=eval_dir / "preds_claude_opus.jsonl",
            )

        by_model: dict[str, list[dict[str, Any]]] = {
            "bm25_10": bm25_rows,
            "vector_only_10": vec_rows,
            "hybrid_rrf_10": hybrid_rows,
            "rerank_zerank2_10": rerank_zr_rows,
            "rerank_cohere35_10": rerank_coh_rows,
            "rerank_voyage3_10": rerank_voy_rows,
        }
        if agentic_tasks:
            print(f"[Eval] Running {len(agentic_tasks)} agentic rollout streams in parallel: {list(agentic_tasks.keys())}...", flush=True)
            keys_order = list(agentic_tasks.keys())
            outcomes = await asyncio.gather(*[agentic_tasks[k] for k in keys_order])
            raw_map = dict(zip(keys_order, outcomes))
            rrf_rollouts: list[list[dict[str, Any]]] = []
            for k in keys_order:
                if k.startswith("_ds_rrf_"):
                    rrf_rollouts.append(raw_map[k])
                else:
                    by_model[k] = raw_map[k]
            if len(rrf_rollouts) == 4:
                by_model["deepseek_v4_1_flash_4x"] = fuse_rollouts_rrf(items, rrf_rollouts)

        display_map = {
            "bm25_10": ("BM25 @10", "non_agentic"),
            "vector_only_10": ("Vector only @10", "baseline"),
            "hybrid_rrf_10": ("Hybrid RRF @10", "non_agentic"),
            "rerank_zerank2_10": ("Rerank (zerank-2)", "non_agentic"),
            "rerank_cohere35_10": ("Rerank (cohere-3.5)", "non_agentic"),
            "rerank_voyage3_10": ("Rerank (voyage-3)", "non_agentic"),
            "deepseek_v4_1_flash_1x": ("DeepSeek-V4.1 (1x)", "agentic"),
            "deepseek_v4_1_flash_high": ("DeepSeek-V4.1 (high)", "agentic"),
            "deepseek_v4_1_flash_4x": ("DeepSeek-V4.1 (4x RRF)", "agentic"),
            "claude_haiku": ("Claude Haiku", "agentic"),
            "claude_sonnet": ("Claude Sonnet", "agentic"),
            "claude_opus": ("Claude Opus", "agentic"),
        }

        summary_models: list[dict[str, Any]] = []
        for model_key, rows in by_model.items():
            (eval_dir / f"results_{model_key}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )
            agg = aggregate_metrics(rows)
            by_ev: dict[str, list[float]] = {}
            for r in rows:
                by_ev.setdefault(r["event_id"], []).append(float(r["metrics"]["ndcg"]))
            ev_ndcg = {ev: round(sum(v) / len(v), 4) for ev, v in sorted(by_ev.items())}

            label, kind = display_map.get(model_key, (model_key, "agentic"))
            entry: dict[str, Any] = {
                "model_key": model_key,
                "label": label,
                "kind": kind,
                "metrics": agg,
                "ndcg_by_event": ev_ndcg,
            }
            if rows and "turns" in rows[0]:
                entry["avg_turns"] = round(sum(float(r.get("turns", 0)) for r in rows) / len(rows), 2)
                entry["avg_search_calls"] = round(sum(float(r.get("search_calls", 0)) for r in rows) / len(rows), 2)
                entry["avg_read_calls"] = round(sum(float(r.get("read_calls", 0)) for r in rows) / len(rows), 2)
            summary_models.append(entry)

        final_summary = {
            "dataset": "IncidentBench (2025-2026 Multi-Party Technical Incidents)",
            "retrieval_backend": f"Turbopuffer ({TPUF_REGION})",
            "embedding_model": EMBED_MODEL_NAME,
            "rerank_model": RERANK_MODEL_NAME,
            "n_corpus_docs": len(docs),
            "n_questions": len(items),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "models": summary_models,
        }
        (eval_dir / "eval_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

        print("\n=== FINAL EVALUATION SUMMARY (SID-1 METRICS) ===", flush=True)
        for m in summary_models:
            mm = m["metrics"]
            print(
                f"  {m['label']:24s} | NDCG={mm['ndcg']:.3f} (DNF={mm['dnf_ndcg']:.3f}) | "
                f"Recall={mm['recall']:.3f} | Prec={mm['precision']:.3f} | F1={mm['f1']:.3f} | "
                f"PerfectNDCG={mm['perfect_ndcg_rate']:.3f} | AvgDocs={mm['num_reported']:.2f}",
                flush=True,
            )
        return final_summary
    finally:
        await backend.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate IncidentBench dataset with SID-1 retrieval metrics via Turbopuffer.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/decrypted"))
    parser.add_argument("--eval-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--models",
        type=str,
        default="deepseek,haiku,sonnet,opus",
        help="Comma-separated agentic models to evaluate (deepseek,haiku,sonnet,opus)",
    )
    parser.add_argument("--max-questions", type=int, default=0, help="Evaluate only first N questions (0 = all)")
    parser.add_argument("--namespace", type=str, default=TPUF_NAMESPACE, help="Turbopuffer namespace name")
    parser.add_argument("--force-reindex", action="store_true")
    args = parser.parse_args()
    models_list = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    asyncio.run(
        run_evaluation(
            data_dir=args.data_dir,
            eval_dir=args.eval_dir,
            models_to_run=models_list,
            max_questions=args.max_questions,
            force_reindex=args.force_reindex,
            namespace_name=args.namespace,
        )
    )


if __name__ == "__main__":
    main()
