from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel


class RetrievalThresholds(BaseModel):
    chunk_target_tokens: int = 200
    chunk_overlap_tokens: int = 40
    top_k_dense: int = 10
    top_k_bm25: int = 10
    top_k_rerank: int = 3
    rrf_k: int = 60
    min_evidence_score: float = 0.15
    max_verify_seconds: float = 7.5
    max_nli_pairs: int = 24


class NLIThresholds(BaseModel):
    entailment_threshold: float = 0.40
    contradiction_threshold: float = 0.75


class ScoringThresholds(BaseModel):
    contradiction_reliability_cap: float = 0.35
    trustworthy_min_reliability: float = 0.75
    partially_reliable_min_reliability: float = 0.45
    misleading_min_reliability: float = 0.20
    accept_min_reliability: float = 0.75
    reject_max_reliability: float = 0.35
    trust_tiers: dict[str, float] = {
        "verified": 1.0,
        "standard": 0.75,
        "unverified": 0.40,
    }


class ThresholdsConfig(BaseModel):
    retrieval: RetrievalThresholds = RetrievalThresholds()
    nli: NLIThresholds = NLIThresholds()
    scoring: ScoringThresholds = ScoringThresholds()


def load_thresholds(path: Path | None = None) -> ThresholdsConfig:
    target = path or (Path(__file__).resolve().parent / "thresholds.yaml")
    if not target.exists():
        return ThresholdsConfig()
    data: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return ThresholdsConfig.model_validate(data)


thresholds = load_thresholds()
