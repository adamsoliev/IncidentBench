"""Decrypt BrowseComp-Plus-style XOR-obfuscated IncidentBench queries locally.

Usage:
    # From Hugging Face Hub (default):
    uv run python scripts/decrypt_dataset.py --out-dir data/decrypted

    # From a local Parquet folder (offline verification):
    uv run python scripts/decrypt_dataset.py --local-hf-dir ../IncidentBench-hf --out-dir data/decrypted --verify

IMPORTANT: Never commit decrypted plaintext queries to public repositories or include them in training data.
Canary: INCIDENTBENCH:2026:DO_NOT_TRAIN:7f9a3e1c-4b2d-4e8a-9c51-8e2f4a6b1d09
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

DEFAULT_REPO_ID = "adamsoliev/IncidentBench"
EXPECTED_CANARY = "INCIDENTBENCH:2026:DO_NOT_TRAIN:7f9a3e1c-4b2d-4e8a-9c51-8e2f4a6b1d09"


def derive_xor_stream(canary: str, length: int) -> bytes:
    seed = canary.encode("utf-8")
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(out[:length])


def xor_decrypt_str(ciphertext_b64: str, canary: str) -> str:
    obf = base64.b64decode(ciphertext_b64.encode("ascii"))
    key = derive_xor_stream(canary, len(obf))
    raw = bytes(a ^ b for a, b in zip(obf, key))
    return raw.decode("utf-8")


def load_parquet_rows(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def resolve_files(repo_id: str, local_hf_dir: Path | None) -> tuple[Path, Path]:
    if local_hf_dir is not None:
        return (
            local_hf_dir / "data" / "queries" / "test-00000-of-00001.parquet",
            local_hf_dir / "data" / "corpus" / "train-00000-of-00001.parquet",
        )
    from huggingface_hub import hf_hub_download

    q_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="data/queries/test-00000-of-00001.parquet",
        )
    )
    c_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="data/corpus/train-00000-of-00001.parquet",
        )
    )
    return q_path, c_path


def decrypt_and_export(
    repo_id: str,
    local_hf_dir: Path | None,
    out_dir: Path,
    verify: bool = False,
) -> tuple[int, int]:
    q_parquet, c_parquet = resolve_files(repo_id, local_hf_dir)
    q_rows = load_parquet_rows(q_parquet)
    c_rows = load_parquet_rows(c_parquet)

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_by_id: dict[str, dict[str, Any]] = {}
    corpus_out = out_dir / "corpus.jsonl"
    with corpus_out.open("w", encoding="utf-8") as cfh:
        for doc in c_rows:
            corpus_by_id[str(doc["docid"])] = doc
            cfh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    decrypted_items: list[dict[str, Any]] = []
    queries_out = out_dir / "queries_decrypted.jsonl"
    with queries_out.open("w", encoding="utf-8") as qfh:
        for row in q_rows:
            canary = str(row["canary"])
            item = {
                "question_id": row["question_id"],
                "event_id": row["event_id"],
                "question": xor_decrypt_str(str(row["question_xor"]), canary),
                "as_of_date": row["as_of_date"],
                "provenance_platform": row["provenance_platform"],
                "provenance_url": row["provenance_url"],
                "provenance_quote": xor_decrypt_str(str(row["provenance_quote_xor"]), canary),
                "answer_canonical": xor_decrypt_str(str(row["answer_canonical_xor"]), canary),
                "answer_aliases": json.loads(xor_decrypt_str(str(row["answer_aliases_xor"]), canary)),
                "is_implicit": bool(row["is_implicit"]),
                "proof_dag": json.loads(xor_decrypt_str(str(row["proof_dag_xor"]), canary)),
                "primary_minimal_path": list(row["primary_minimal_path"]),
                "evidence_docids": list(row["evidence_docids"]),
                "bridge_docids": list(row["bridge_docids"]),
                "gold_docids": list(row["gold_docids"]),
                "alternate_minimal_paths": json.loads(str(row["alternate_minimal_paths_json"])),
                "quarantined_mirrors": list(row["quarantined_mirrors"]),
                "negative_exclusion_union": list(row["negative_exclusion_union"]),
                "doc_metadata": json.loads(str(row["doc_metadata_json"])),
                "negative_docids": list(row["negative_docids"]),
                "negative_details": json.loads(str(row["negative_details_json"])),
                "audit_log": json.loads(str(row["audit_log_json"])),
                "canary": canary,
            }
            decrypted_items.append(item)
            qfh.write(json.dumps(item, ensure_ascii=False) + "\n")

    if verify:
        total_spans = 0
        for item in decrypted_items:
            assert len(item["primary_minimal_path"]) >= 2, f"Single-doc P1 on {item['question_id']}"
            assert not (set(item["negative_exclusion_union"]) & set(item["negative_docids"])), "Exclusion overlap"
            for node in item["proof_dag"]["nodes"]:
                for span in node.get("spans") or []:
                    total_spans += 1
                    doc = corpus_by_id[span["docid"]]
                    raw_b = str(doc["text"]).encode("utf-8")
                    sliced = raw_b[int(span["byte_start"]) : int(span["byte_end"])]
                    expected = str(span["verbatim"]).encode("utf-8")
                    sha_ok = hashlib.sha256(sliced).hexdigest()[:8] == str(span["sha256_prefix"])
                    assert sliced == expected and sha_ok, f"Span byte-offset mismatch on {item['question_id']}"
        print(f"[Verify OK] {len(decrypted_items)} decrypted items | {len(corpus_by_id)} corpus docs | {total_spans}/{total_spans} byte-offset spans verified")

    return len(decrypted_items), len(c_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Decrypt IncidentBench XOR-obfuscated queries locally.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--local-hf-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/decrypted"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    n_q, n_c = decrypt_and_export(args.repo_id, args.local_hf_dir, args.out_dir, verify=args.verify)
    print(f"Wrote {n_q} decrypted queries to {args.out_dir / 'queries_decrypted.jsonl'} and {n_c} docs to {args.out_dir / 'corpus.jsonl'}")


if __name__ == "__main__":
    main()
