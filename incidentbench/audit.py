"""Deterministic integrity auditor for the IncidentBench multi-hop retrieval dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from incidentbench.schemas import CorpusDocument, VerifiedDatasetItem


def audit_dataset(data_dir: Path) -> dict[str, Any]:
    """Verify every structural, UTF-8 byte-offset, provenance, and purity invariant deterministically."""
    corpus_full_path = data_dir / "corpus.jsonl"
    dataset_path = data_dir / "queries_decrypted.jsonl"
    p4_path = data_dir / "gate_p4_report.json"

    corpus_by_id: dict[str, CorpusDocument] = {}
    with corpus_full_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                doc = CorpusDocument.model_validate_json(line)
                corpus_by_id[doc.docid] = doc

    items: list[VerifiedDatasetItem] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(VerifiedDatasetItem.model_validate_json(line))

    violations: list[str] = []
    total_spans = 0
    verified_spans = 0
    total_negs = 0
    total_synth_negs = 0
    event_counts: Counter[str] = Counter()
    platform_counts: Counter[str] = Counter()
    multi_party_items = 0
    implicit_items = 0

    for item in items:
        event_counts[item.event_id] += 1
        platform_counts[item.provenance_platform] += 1
        if item.audit_log.distinct_parties_in_p1 >= 2:
            multi_party_items += 1
        if item.is_implicit:
            implicit_items += 1

        if len(item.primary_minimal_path) < 2:
            violations.append(f"{item.question_id}: primary_minimal_path has <2 docs")
        if not item.provenance_url or not item.provenance_quote:
            violations.append(f"{item.question_id}: missing human provenance url/quote")

        # Verify all referenced docids exist in corpus.jsonl
        referenced: set[str] = (
            set(item.primary_minimal_path)
            | set(item.gold_docids)
            | set(item.bridge_docids)
            | set(item.quarantined_mirrors)
            | set(item.negative_docids)
        )
        for alt_p in item.alternate_minimal_paths:
            referenced.update(alt_p)
        missing_docs = [d for d in referenced if d not in corpus_by_id]
        if missing_docs:
            violations.append(f"{item.question_id}: missing corpus docids {missing_docs[:3]}")

        # Verify strict disjointness between negative_exclusion_union and negative_docids
        overlap = set(item.negative_exclusion_union) & set(item.negative_docids)
        if overlap:
            violations.append(f"{item.question_id}: exclusion/negative overlap {sorted(overlap)[:3]}")

        # Verify 100% of SpanAnchor UTF-8 byte offsets and sha256 prefixes
        for node in item.proof_dag.nodes:
            for span in node.spans:
                total_spans += 1
                doc = corpus_by_id.get(span.docid)
                if doc is None:
                    violations.append(f"{item.question_id}/{node.claim_id}: span docid missing")
                    continue
                raw_bytes = doc.text.encode("utf-8")
                sliced_bytes = raw_bytes[span.byte_start : span.byte_end]
                expected_bytes = span.verbatim.encode("utf-8")
                sha_actual = hashlib.sha256(sliced_bytes).hexdigest()[:8]
                if sliced_bytes != expected_bytes or sha_actual != span.sha256_prefix:
                    violations.append(f"{item.question_id}/{node.claim_id}: byte-offset/sha256 mismatch on {span.docid}")
                else:
                    verified_spans += 1

        total_negs += len(item.negative_docids)
        total_synth_negs += sum(1 for n in item.negative_details if n.is_synthetic)

    p4_report = json.loads(p4_path.read_text(encoding="utf-8")) if p4_path.exists() else None
    n_items = max(1, len(items))
    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations_sample": violations[:15],
        "verified_items": len(items),
        "corpus_full_docs": len(corpus_by_id),
        "real_docs": sum(1 for d in corpus_by_id.values() if d.source_tier != "synthetic_patch"),
        "synthetic_patch_docs": sum(1 for d in corpus_by_id.values() if d.source_tier == "synthetic_patch"),
        "event_counts": dict(event_counts),
        "platform_counts": dict(platform_counts),
        "multi_party_items": multi_party_items,
        "implicit_items": implicit_items,
        "total_spans": total_spans,
        "verified_spans": verified_spans,
        "avg_negatives_per_item": round(total_negs / n_items, 2),
        "avg_synth_negatives_per_item": round(total_synth_negs / n_items, 2),
        "gate_p4": p4_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit IncidentBench dataset structural and purity invariants.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/decrypted"))
    args = parser.parse_args()
    report = audit_dataset(args.data_dir)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
