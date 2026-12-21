"""Pydantic models for `domain.yaml` (specs/04 §1).

Every threshold, model id, prompt path and metadata field is validated at startup so a bad
config fails fast instead of silently degrading retrieval or citation quality.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DomainSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    config_version: str


class BackendsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search: Literal["agent_retrieval", "in_memory"] = "agent_retrieval"
    observability: Literal["postgres", "langfuse", "both"] = "postgres"
    decision_backend: Literal["jev", "self_hosted"] = "jev"
    decision_model: str = "jev-latest"
    # Self-hosted decision endpoint; empty -> $SELF_HOSTED_DECISION_BASE_URL -> http://localhost:8000
    self_hosted_decision_base_url: str = ""


class AgentRetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str
    location: str = "us-central1"
    search_mode: Literal["exact_knn", "ann_index"] = "exact_knn"
    ann_min_replicas: int = 1
    ann_max_replicas: int = 1


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contextualizer: str
    reformulator: str
    generator: str
    embedding: str
    embedding_dimensions: int = 1024
    reranker: str


class PromptsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contextualizer: str
    reformulator: str
    generator: str


class MetadataField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: Literal["string", "integer", "number", "boolean"] = "string"
    filterable: bool = True


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["recursive", "structure_aware"] = "structure_aware"
    max_tokens: int = 1000
    min_tokens: int = 100
    overlap_tokens: int = 100


class QualityGatesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_empty_ratio: float = 0.15
    max_duplicate_ratio: float = 0.05
    max_overlong_ratio: float = 0.35


class InjectionScanConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    threshold: float = 0.70


class IngestionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    quality_gates: QualityGatesConfig = Field(default_factory=QualityGatesConfig)
    injection_scan: InjectionScanConfig = Field(default_factory=InjectionScanConfig)


class RoutingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: str
    labels: list[str] = Field(default_factory=lambda: ["in_domain", "out_of_domain", "chitchat"])
    min_confidence: float = 0.70
    injection_threshold: float = 0.70


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    top_k_initial: int = 50
    top_k_rerank: int = 8
    rerank_high_threshold: float = 0.80
    rerank_low_threshold: float = 0.25
    max_search_loops: int = 2
    latency_budget_ms: int = 6000


class CitationsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    similarity_threshold: float = 0.90
    max_repair_retries: int = 2
    fallback_mode: Literal["refuse", "strip_unverified"] = "refuse"


class DomainConfig(BaseModel):
    """Validated representation of `configs/<domain>.yaml`."""

    model_config = ConfigDict(extra="forbid")

    domain: DomainSection
    backends: BackendsConfig
    agent_retrieval: AgentRetrievalConfig
    models: ModelsConfig
    prompts: PromptsConfig
    metadata_schema: list[MetadataField] = Field(default_factory=list)
    ingestion: IngestionConfig
    routing: RoutingConfig
    retrieval: RetrievalConfig
    citations: CitationsConfig

    @model_validator(mode="after")
    def _validate_invariants(self) -> DomainConfig:
        chunking = self.ingestion.chunking
        if chunking.min_tokens > chunking.max_tokens:
            raise ValueError("ingestion.chunking.min_tokens must be <= max_tokens")
        if chunking.overlap_tokens >= chunking.max_tokens:
            raise ValueError("ingestion.chunking.overlap_tokens must be < max_tokens")
        if self.models.embedding_dimensions <= 0:
            raise ValueError("models.embedding_dimensions must be positive")
        if self.retrieval.top_k_initial <= 0 or self.retrieval.top_k_rerank <= 0:
            raise ValueError("retrieval.top_k_* must be positive")
        if self.retrieval.top_k_rerank > self.retrieval.top_k_initial:
            raise ValueError("retrieval.top_k_rerank must be <= top_k_initial")
        if self.retrieval.max_search_loops < 0 or self.citations.max_repair_retries < 0:
            raise ValueError("retry/loop budgets must be non-negative")
        if self.retrieval.rerank_low_threshold >= self.retrieval.rerank_high_threshold:
            raise ValueError(
                "retrieval.rerank_low_threshold must be < retrieval.rerank_high_threshold"
            )
        if not self.routing.policy.strip():
            raise ValueError("routing.policy must not be empty")
        labels = set(self.routing.labels)
        if not {"in_domain", "out_of_domain", "chitchat"} <= labels:
            raise ValueError("routing.labels must include in_domain, out_of_domain and chitchat")
        field_names = [field.name for field in self.metadata_schema]
        if len(set(field_names)) != len(field_names):
            raise ValueError("metadata_schema field names must be unique")

        probabilities: tuple[tuple[str, float], ...] = (
            ("routing.min_confidence", self.routing.min_confidence),
            ("routing.injection_threshold", self.routing.injection_threshold),
            ("ingestion.injection_scan.threshold", self.ingestion.injection_scan.threshold),
            (
                "ingestion.quality_gates.max_empty_ratio",
                self.ingestion.quality_gates.max_empty_ratio,
            ),
            (
                "ingestion.quality_gates.max_duplicate_ratio",
                self.ingestion.quality_gates.max_duplicate_ratio,
            ),
            (
                "ingestion.quality_gates.max_overlong_ratio",
                self.ingestion.quality_gates.max_overlong_ratio,
            ),
            ("retrieval.rerank_high_threshold", self.retrieval.rerank_high_threshold),
            ("retrieval.rerank_low_threshold", self.retrieval.rerank_low_threshold),
            ("citations.similarity_threshold", self.citations.similarity_threshold),
        )
        for name, value in probabilities:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1], got {value}")
        return self
