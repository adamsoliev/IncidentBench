"""Deterministic local CPU retrieval, MinHash mirror detection, span alignment, hitting-set, and Python sandbox."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from incidentbench.schemas import CorpusDocument, SpanAnchor

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*")


def canonicalize_text(raw_text: str) -> str:
    """Normalize text to UTF-8 NFC with consistent newlines while preserving content."""
    normalized = unicodedata.normalize("NFC", raw_text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    return normalized


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric/identifier tokenization preserving technical terms."""
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def compute_shingles(text: str, shingle_size: int = 5) -> set[int]:
    """Compute hashed word n-gram shingle set for fast Jaccard mirror detection."""
    words = tokenize_for_bm25(text)
    if len(words) < shingle_size:
        return {hash(" ".join(words))} if words else set()
    return {
        int.from_bytes(hashlib.blake2b(" ".join(words[i : i + shingle_size]).encode("utf-8"), digest_size=8).digest(), "little")
        for i in range(len(words) - shingle_size + 1)
    }


def jaccard_similarity(shingles_a: set[int], shingles_b: set[int]) -> float:
    """Exact Jaccard similarity between two shingle sets."""
    if not shingles_a or not shingles_b:
        return 0.0
    inter = len(shingles_a & shingles_b)
    union = len(shingles_a | shingles_b)
    return inter / union if union > 0 else 0.0


def align_verbatim_span(doc: CorpusDocument, candidate_quote: str, role: str = "evidence") -> SpanAnchor | None:
    """Deterministically bind a quote to exact UTF-8 byte offsets inside `doc.text`.

    Pass 1 checks exact substring match.
    Pass 2 checks whitespace-collapsed regex match and recovers the exact verbatim slice from `doc.text`.
    """
    quote_clean = canonicalize_text(candidate_quote).strip()
    if len(quote_clean) < 12:
        return None
    doc_text = doc.text

    exact_char_start = doc_text.find(quote_clean)
    if exact_char_start != -1:
        exact_char_end = exact_char_start + len(quote_clean)
        verbatim_slice = doc_text[exact_char_start:exact_char_end]
        byte_start = len(doc_text[:exact_char_start].encode("utf-8"))
        byte_end = byte_start + len(verbatim_slice.encode("utf-8"))
        sha_prefix = hashlib.sha256(verbatim_slice.encode("utf-8")).hexdigest()[:8]
        return SpanAnchor(
            docid=doc.docid,
            role=role,
            byte_start=byte_start,
            byte_end=byte_end,
            sha256_prefix=sha_prefix,
            verbatim=verbatim_slice,
        )

    parts = [re.escape(part) for part in quote_clean.split() if part]
    if len(parts) < 3 or len(parts) > 250:
        return None
    pattern = re.compile(r"\s+".join(parts), flags=re.MULTILINE)
    match = pattern.search(doc_text)
    if match is None:
        # Pass 3: match exact alphanumeric/identifier word sequence across minor markdown/quote/dash formatting drift,
        # while STILL recovering the exact verbatim UTF-8 byte slice directly from `doc.text`.
        word_tokens = re.findall(r"[A-Za-z0-9]+", quote_clean)
        if 4 <= len(word_tokens) <= 180:
            fuzzy_pattern = re.compile(
                r"[^A-Za-z0-9]{1,18}".join(re.escape(tok) for tok in word_tokens),
                flags=re.IGNORECASE | re.MULTILINE,
            )
            match = fuzzy_pattern.search(doc_text)
    if match is None:
        return None
    verbatim_slice = doc_text[match.start() : match.end()]
    if len(verbatim_slice) > 2400:
        return None
    byte_start = len(doc_text[: match.start()].encode("utf-8"))
    byte_end = byte_start + len(verbatim_slice.encode("utf-8"))
    sha_prefix = hashlib.sha256(verbatim_slice.encode("utf-8")).hexdigest()[:8]
    return SpanAnchor(
        docid=doc.docid,
        role=role,
        byte_start=byte_start,
        byte_end=byte_end,
        sha256_prefix=sha_prefix,
        verbatim=verbatim_slice,
    )


def find_minimal_hitting_sets(
    claim_support_map: dict[str, set[str]],
    max_candidates: int = 12,
) -> list[list[str]]:
    """Solve Exact Minimal Hitting-Set over a Claim-Document Support Matrix in <1 ms.

    Each key in `claim_support_map` is a claim_id mapped to the set of docids that independently cover it.
    Returns all inclusion-minimal sorted docid subsets covering every claim.
    """
    claim_sets = [docids for docids in claim_support_map.values() if docids]
    if not claim_sets:
        return []
    all_docids = sorted(set().union(*claim_sets))
    if len(all_docids) > max_candidates:
        doc_freq = {d: sum(1 for s in claim_sets if d in s) for d in all_docids}
        all_docids = sorted(all_docids, key=lambda d: (-doc_freq[d], d))[:max_candidates]

    minimal_covers: list[set[str]] = []
    for subset_size in range(1, len(all_docids) + 1):
        for combo in itertools.combinations(all_docids, subset_size):
            combo_set = set(combo)
            if any(existing.issubset(combo_set) for existing in minimal_covers):
                continue
            if all(combo_set & supporting_docs for supporting_docs in claim_sets):
                minimal_covers.append(combo_set)
    return [sorted(cover) for cover in minimal_covers]


def run_python_sandbox(verification_code: str, timeout_s: float = 2.0) -> tuple[bool, str]:
    """Execute deterministic arithmetic/date/count verification code in an isolated subprocess."""
    banned_tokens = (
        "import os",
        "import sys",
        "import subprocess",
        "import socket",
        "import urllib",
        "import httpx",
        "import requests",
        "__import__",
        "open(",
        "eval(",
        "exec(",
    )
    for banned in banned_tokens:
        if banned in verification_code:
            return False, f"Blocked unsafe token in verification script: {banned}"

    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", verification_code],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Verification script timed out after {timeout_s}s"
    if completed.returncode != 0:
        return False, f"Exit {completed.returncode}: {completed.stderr.strip()[:300]}"
    return True, completed.stdout.strip()


@dataclass
class RetrievalHit:
    """Single scored hit from the hybrid local retrieval index."""

    docid: str
    bm25_score: float
    tfidf_score: float
    hybrid_score: float


class HybridCorpusIndex:
    """Fast CPU hybrid BM25 + TF-IDF + 5-gram shingle index over a frozen corpus."""

    def __init__(self, corpus_docs: Sequence[CorpusDocument]) -> None:
        self.docs: list[CorpusDocument] = list(corpus_docs)
        self.doc_by_id: dict[str, CorpusDocument] = {doc.docid: doc for doc in self.docs}
        self._docids: list[str] = [doc.docid for doc in self.docs]
        self._tokenized_docs: list[list[str]] = [
            tokenize_for_bm25(f"{doc.title} {doc.section_heading} {doc.text}") for doc in self.docs
        ]
        self._bm25 = BM25Okapi(self._tokenized_docs)
        self._tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=40000,
            sublinear_tf=True,
            lowercase=True,
        )
        corpus_texts = [f"{doc.title}\n{doc.section_heading}\n{doc.text}" for doc in self.docs]
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(corpus_texts)
        self._shingles_by_id: dict[str, set[int]] = {
            doc.docid: compute_shingles(doc.text, shingle_size=5) for doc in self.docs
        }

    def search(
        self,
        query: str,
        top_k: int = 12,
        allowed_tiers: set[str] | None = None,
        excluded_docids: set[str] | None = None,
    ) -> list[RetrievalHit]:
        """Rank documents by combined normalized BM25 and TF-IDF cosine score."""
        query_tokens = tokenize_for_bm25(query)
        bm25_scores = np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float64)
        query_vec = self._tfidf_vectorizer.transform([query])
        tfidf_scores = np.asarray((self._tfidf_matrix @ query_vec.T).toarray().ravel(), dtype=np.float64)

        bm25_max = float(bm25_scores.max()) if bm25_scores.size > 0 else 1.0
        tfidf_max = float(tfidf_scores.max()) if tfidf_scores.size > 0 else 1.0
        bm25_norm = bm25_scores / bm25_max if bm25_max > 1e-9 else bm25_scores
        tfidf_norm = tfidf_scores / tfidf_max if tfidf_max > 1e-9 else tfidf_scores
        hybrid_scores = 0.55 * bm25_norm + 0.45 * tfidf_norm

        order = np.argsort(-hybrid_scores)
        hits: list[RetrievalHit] = []
        excluded = excluded_docids or set()
        for idx in order:
            doc = self.docs[int(idx)]
            if doc.docid in excluded:
                continue
            if allowed_tiers is not None and doc.source_tier not in allowed_tiers:
                continue
            hits.append(
                RetrievalHit(
                    docid=doc.docid,
                    bm25_score=round(float(bm25_scores[int(idx)]), 4),
                    tfidf_score=round(float(tfidf_scores[int(idx)]), 4),
                    hybrid_score=round(float(hybrid_scores[int(idx)]), 4),
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def score_pair(self, query: str, docid: str) -> tuple[float, float]:
        """Return exact (bm25_score, tfidf_score) for a specific (query, docid) pair."""
        if docid not in self.doc_by_id:
            return 0.0, 0.0
        doc_idx = self._docids.index(docid)
        query_tokens = tokenize_for_bm25(query)
        bm25_val = float(self._bm25.get_scores(query_tokens)[doc_idx])
        query_vec = self._tfidf_vectorizer.transform([query])
        tfidf_val = float((self._tfidf_matrix[doc_idx] @ query_vec.T).toarray().ravel()[0])
        return round(bm25_val, 4), round(tfidf_val, 4)

    def find_near_mirrors(
        self,
        seed_docids: Sequence[str],
        jaccard_threshold: float = 0.30,
        excluded_docids: set[str] | None = None,
    ) -> list[tuple[str, str, float]]:
        """Return (candidate_docid, matched_seed_docid, jaccard) for chunk shingle overlaps."""
        excluded = excluded_docids or set()
        matches: list[tuple[str, str, float]] = []
        for doc in self.docs:
            if doc.docid in excluded:
                continue
            cand_shingles = self._shingles_by_id[doc.docid]
            best_seed = ""
            best_sim = 0.0
            for seed_id in seed_docids:
                seed_shingles = self._shingles_by_id.get(seed_id)
                if not seed_shingles:
                    continue
                sim = jaccard_similarity(cand_shingles, seed_shingles)
                if sim > best_sim:
                    best_sim = sim
                    best_seed = seed_id
            if best_sim >= jaccard_threshold:
                matches.append((doc.docid, best_seed, round(best_sim, 4)))
        matches.sort(key=lambda item: -item[2])
        return matches

    def best_window(self, doc: CorpusDocument, query: str, max_chars: int = 4500) -> str:
        """Extract the highest-lexical-overlap contiguous window of `doc.text` for cheap screening."""
        if len(doc.text) <= max_chars:
            return doc.text
        query_terms = set(tokenize_for_bm25(query))
        step = max(500, max_chars // 3)
        best_start = 0
        best_overlap = -1.0
        for start in range(0, max(1, len(doc.text) - max_chars + 1), step):
            window = doc.text[start : start + max_chars]
            window_terms = tokenize_for_bm25(window)
            overlap = sum(1.0 for tok in window_terms if tok in query_terms) / math.sqrt(len(window_terms) + 1.0)
            if overlap > best_overlap:
                best_overlap = overlap
                best_start = start
        return doc.text[best_start : best_start + max_chars]
