"""Typed data contracts for the IncidentBench multi-hop retrieval dataset pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SourceTier = Literal[
    "primary_party",
    "independent_auditor",
    "official_oversight",
    "contemporaneous_rumor",
    "secondary_commentary",
    "sibling_distractor",
    "synthetic_patch",
]

ProofOp = Literal[
    "EXTRACT",
    "JOIN",
    "FILTER",
    "AGGREGATE",
    "ARITHMETIC",
    "TEMPORAL_ALIGN",
    "COMPARE",
    "NEGATE_EXHAUST",
]

NegativeArchetype = Literal[
    "A1-TEMP",
    "A2-PART",
    "A3-HOMO",
    "A4-HONE",
    "A5-CONT",
    "A6-TRAP",
    "A7-SCOP",
]


class CorpusDocument(BaseModel):
    """Atomic, content-addressed section document inside a frozen event corpus."""

    docid: str
    event_id: str
    parent_url: str
    title: str
    author_org: str
    published_at: str
    source_tier: SourceTier
    section_index: int
    section_heading: str
    text: str
    char_length: int
    word_count: int
    sha256_content: str


class RawPublicComment(BaseModel):
    """Raw public comment or discourse item harvested for question mining."""

    comment_id: str
    event_id: str
    platform: Literal["hn", "lesswrong", "oversight_letter", "blog"]
    thread_id: str
    thread_title: str
    thread_url: str
    author: str
    posted_at: str
    score: int
    text: str


class HarvestedQuestion(BaseModel):
    """Candidate real human question extracted and normalized from public discourse."""

    question_id: str
    event_id: str
    raw_question: str
    normalized_question: str
    source_platform: str
    source_comment_id: str
    source_url: str
    source_quote: str
    posted_at: str
    topic_tags: list[str] = Field(default_factory=list)
    hint_docids: list[str] = Field(default_factory=list)


class SpanAnchor(BaseModel):
    """Deterministically verified UTF-8 byte-offset quote inside a corpus doc."""

    docid: str
    role: str = "evidence"
    byte_start: int
    byte_end: int
    sha256_prefix: str
    verbatim: str


class ProofNode(BaseModel):
    """Typed atomic claim node inside a Proof DAG."""

    claim_id: str
    op: ProofOp
    text: str
    depends_on: list[str] = Field(default_factory=list)
    spans: list[SpanAnchor] = Field(default_factory=list)


class ProofDag(BaseModel):
    """Complete verified Proof DAG connecting spans to the final answer."""

    nodes: list[ProofNode]
    terminal_claim_id: str
    verification_code: str | None = None
    topology: str = "multi_party_reconcile"


class NegativeDocRecord(BaseModel):
    """Purity-verified hard negative with archetype and sourcing metadata."""

    docid: str
    archetype: NegativeArchetype
    source_recipe: str
    bm25_score: float
    tfidf_score: float
    is_synthetic: bool = False


class DocRelevanceMeta(BaseModel):
    """Graded relevance and topological hop role for a target document."""

    grade: int
    role: Literal["primary_gold", "primary_bridge", "alternate_valid", "quarantined_mirror"]
    hop_rank: int
    perturb_sensitive: bool


class AuditLog(BaseModel):
    """End-to-end automated verification audit record for a dataset item."""

    closed_book_deepseek_pass_rate: float
    closed_book_claude_passed: bool
    dual_family_oracle_agreement: bool
    masked_oracle_passed: bool
    masked_loo_all_necessary: bool
    do_perturbation_passed: bool
    red_team_escaped: bool
    red_team_hits_quarantined: int
    python_sandbox_verified: bool
    distinct_parties_in_p1: int
    negative_p2b_leaks_caught: int
    negative_p3_conspiracy_passed: bool


class VerifiedDatasetItem(BaseModel):
    """Final IncidentBench multi-hop retrieval item matching the SID-1 / BrowseComp-Plus contract."""

    question_id: str
    event_id: str
    question: str
    as_of_date: str
    provenance_platform: str
    provenance_url: str
    provenance_quote: str
    answer_canonical: str
    answer_aliases: list[str] = Field(default_factory=list)
    is_implicit: bool = False
    proof_dag: ProofDag
    primary_minimal_path: list[str]
    evidence_docids: list[str]
    bridge_docids: list[str]
    gold_docids: list[str]
    alternate_minimal_paths: list[list[str]] = Field(default_factory=list)
    quarantined_mirrors: list[str] = Field(default_factory=list)
    negative_exclusion_union: list[str]
    doc_metadata: dict[str, DocRelevanceMeta]
    negative_docids: list[str]
    negative_details: list[NegativeDocRecord]
    audit_log: AuditLog
