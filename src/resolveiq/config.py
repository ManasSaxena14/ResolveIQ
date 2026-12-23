"""Configuration loading and validation.

Every tunable setting lives in ``configs/config.yaml``. Secrets such as API keys
are read from environment variables (optionally via a local ``.env`` file) and
are never stored in the YAML file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
CONFIG_ENV_VAR = "RESOLVEIQ_CONFIG"
PROVIDER_ENV_VAR = "RESOLVEIQ_LLM_PROVIDER"
RUNTIME_ENV_VAR = "RESOLVEIQ_RUNTIME"
TRUST_PROXY_ENV_VAR = "RESOLVEIQ_TRUST_PROXY"

ProviderName = Literal["ollama", "gemini", "groq", "openrouter"]


class _StrictModel(BaseModel):
    """Base model that rejects unknown keys, so typos in the YAML fail loudly."""

    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_StrictModel):
    name: str = "ResolveIQ"
    company_name: str


class RagConfig(_StrictModel):
    embedding_model: str
    query_prefix: str = ""
    collection: str
    chunk_tokens: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    top_k: int = Field(gt=0)
    candidate_k: int = Field(gt=0)
    hybrid: bool
    rerank: bool
    reranker_model: str
    refusal_threshold: float = Field(ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, gt=0)

    @model_validator(mode="after")
    def _check_sizes(self) -> RagConfig:
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("rag.chunk_overlap must be smaller than rag.chunk_tokens")
        if self.candidate_k < self.top_k:
            raise ValueError("rag.candidate_k must be greater than or equal to rag.top_k")
        return self


class ProviderConfig(_StrictModel):
    model: str
    base_url: str
    api_key_env: str | None = None
    # Overrides llm.max_tokens; reasoning models spend part of the budget on thinking.
    max_tokens: int | None = Field(default=None, gt=0)
    # Sent only when set, for models that accept it.
    reasoning_effort: Literal["low", "medium", "high"] | None = None


FREE_OPENROUTER_SUFFIX = ":free"


class LLMConfig(_StrictModel):
    provider: ProviderName
    free_only: bool = True
    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(gt=0)
    timeout_seconds: float = Field(gt=0)
    providers: dict[ProviderName, ProviderConfig]

    @model_validator(mode="after")
    def _check_active_provider(self) -> LLMConfig:
        if self.provider not in self.providers:
            raise ValueError(f"llm.providers has no entry for active provider '{self.provider}'")
        openrouter = self.providers.get("openrouter")
        if (
            self.free_only
            and openrouter is not None
            and not openrouter.model.endswith(FREE_OPENROUTER_SUFFIX)
        ):
            raise ValueError(
                f"llm.free_only is true, so the OpenRouter model must be a free variant "
                f"ending in '{FREE_OPENROUTER_SUFFIX}', got '{openrouter.model}'"
            )
        return self

    @property
    def active(self) -> ProviderConfig:
        """Settings of the provider selected by ``llm.provider``."""
        return self.providers[self.provider]


class DatasetConfig(_StrictModel):
    repo_id: str
    revision: str
    filename: str
    raw_path: Path
    language: str
    label_column: str


class SplitConfig(_StrictModel):
    train: float = Field(gt=0, lt=1)
    validation: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)
    seed: int

    @model_validator(mode="after")
    def _check_total(self) -> SplitConfig:
        if abs(self.train + self.validation + self.test - 1.0) > 1e-6:
            raise ValueError("classifier.split fractions must add up to 1")
        return self


class ClassifierConfig(_StrictModel):
    dataset: DatasetConfig
    split: SplitConfig
    processed_dir: Path
    model_name: str
    max_length: int = Field(gt=0, le=512)
    learning_rate: float = Field(gt=0)
    batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    class_weights: bool
    seeds: list[int] = Field(min_length=1)
    review_threshold: float = Field(ge=0, le=1)
    output_dir: Path


class SemanticConfig(_StrictModel):
    seed_path: Path
    testset_path: Path
    output_dir: Path
    neighbours: int = Field(gt=0)
    temperature: float = Field(gt=0)
    familiar_from: float = Field(ge=0, le=1)
    familiar_full: float = Field(ge=0, le=1)
    queue_c: float = Field(gt=0)
    urgency_c: float = Field(gt=0)
    folds: int = Field(ge=2)
    review_target: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _check_gate(self) -> SemanticConfig:
        if self.familiar_from >= self.familiar_full:
            raise ValueError("semantic.familiar_from must be below semantic.familiar_full")
        return self


class RiskLabelConfig(_StrictModel):
    source_column: str
    positive_values: list[str] = Field(min_length=1)


class XGBoostConfig(_StrictModel):
    n_estimators: int = Field(gt=0)
    learning_rate: float = Field(gt=0, le=1)
    max_depth: int = Field(gt=0)
    min_child_weight: float = Field(ge=0)
    subsample: float = Field(gt=0, le=1)
    colsample_bytree: float = Field(gt=0, le=1)
    early_stopping_rounds: int = Field(gt=0)


class RiskConfig(_StrictModel):
    label: RiskLabelConfig
    output_dir: Path
    features_dir: Path
    queue_folds: int = Field(ge=2)
    text_score_feature: bool = True
    seed: int
    xgboost: XGBoostConfig
    tuning_grid: dict[str, list[float]]
    calibration: Literal["isotonic", "sigmoid"]
    precision_target: float = Field(gt=0, lt=1)
    cost_ratios: list[float] = Field(min_length=1)
    alert_cost_ratio: float = Field(gt=0)

    @model_validator(mode="after")
    def _check_grid(self) -> RiskConfig:
        unknown = set(self.tuning_grid) - set(XGBoostConfig.model_fields)
        if unknown:
            raise ValueError(f"risk.tuning_grid has unknown parameters: {sorted(unknown)}")
        return self


class RegistryConfig(_StrictModel):
    classifier_name: str
    risk_name: str
    semantic_name: str = "resolveiq-semantic"
    alias: str
    cache_dir: Path


class RateLimitConfig(_StrictModel):
    enabled: bool = True
    anonymous_per_minute: int = Field(gt=0)
    key_per_minute: int = Field(gt=0)
    trust_forwarded_for: bool = False


class ServiceConfig(_StrictModel):
    max_text_chars: int = Field(gt=0)
    max_upload_bytes: int = Field(gt=0)
    max_batch_rows: int = Field(gt=0)
    model_source: Literal["registry", "local"]
    runtime: Literal["full", "lite"] = "full"
    lite_dir: Path = Path("models/lite")
    # semantic: decide from the meaning of the ticket when models/semantic exists.
    # transformer: always use the fine-tuned classifier and the XGBoost model alone.
    decisions: Literal["semantic", "transformer"] = "transformer"
    semantic_dir: Path = Path("models/semantic")
    classifier_dir: Path
    risk_dir: Path
    registry: RegistryConfig
    request_log: Path
    rate_limit: RateLimitConfig
    source_base_url: str = ""


class MonitoringConfig(_StrictModel):
    reference_path: Path
    report_dir: Path
    recent_requests: int = Field(gt=0)
    numeric_features: list[str]
    categorical_features: list[str]
    psi_threshold: float = Field(gt=0)
    p_value: float = Field(gt=0, lt=1)
    retrain_drift_share: float = Field(gt=0, le=1)
    retrain_thumbs_down_rate: float = Field(gt=0, le=1)
    min_feedback: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_features(self) -> MonitoringConfig:
        if not self.numeric_features and not self.categorical_features:
            raise ValueError("monitoring needs at least one feature to compare")
        return self


class PathsConfig(_StrictModel):
    kb_dir: Path
    index_dir: Path
    results_dir: Path


class TrackingConfig(_StrictModel):
    enabled: bool = True
    tracking_uri: str


class Settings(_StrictModel):
    project: ProjectConfig
    rag: RagConfig
    llm: LLMConfig
    classifier: ClassifierConfig
    semantic: SemanticConfig
    risk: RiskConfig
    service: ServiceConfig
    monitoring: MonitoringConfig
    paths: PathsConfig
    tracking: TrackingConfig

    @staticmethod
    def resolve(path: Path) -> Path:
        """Resolve a configured path relative to the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path | None = None) -> Settings:
    """Load and validate settings.

    The config file is chosen in this order: the ``path`` argument, the
    ``RESOLVEIQ_CONFIG`` environment variable, then ``configs/config.yaml``.

    ``RESOLVEIQ_LLM_PROVIDER`` overrides ``llm.provider``, ``RESOLVEIQ_RUNTIME``
    overrides ``service.runtime`` and ``RESOLVEIQ_TRUST_PROXY=1`` trusts the
    proxy's X-Forwarded-For header, so a hosted demo needs no config edits.
    """
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    config_path = Path(path or os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    provider = os.environ.get(PROVIDER_ENV_VAR, "").strip()
    if provider and isinstance(raw.get("llm"), dict):
        raw["llm"]["provider"] = provider
    service = raw.get("service")
    if isinstance(service, dict):
        runtime = os.environ.get(RUNTIME_ENV_VAR, "").strip()
        if runtime:
            service["runtime"] = runtime
        if os.environ.get(TRUST_PROXY_ENV_VAR, "").strip().lower() in {"1", "true", "yes"}:
            service.setdefault("rate_limit", {})["trust_forwarded_for"] = True
    return Settings.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the default settings, loaded once per process."""
    return load_config()
