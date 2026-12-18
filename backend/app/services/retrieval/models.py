from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingCache:
    """Bounded LRU cache for text embeddings."""

    def __init__(self, max_size: int = 4096) -> None:
        self.max_size = max_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, text: str) -> Optional[np.ndarray]:
        vec = self._cache.get(text)
        if vec is not None:
            self._cache.move_to_end(text)
        return vec

    def put(self, text: str, vec: np.ndarray) -> None:
        if text in self._cache:
            self._cache.move_to_end(text)
        self._cache[text] = vec
        if len(self._cache) > self.max_size:
            self._cache.popitem(last=False)


class ModelRegistry:
    """Holds all local ML models loaded once at startup with offline enforcement."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or settings.models_dir
        self.embedder: Any = None
        self.reranker: Any = None
        self.nli_tokenizer: Any = None
        self.nli_model: Any = None
        self.nli_id2label: dict[int, str] = {}
        self.span_tokenizer: Any = None
        self.span_detector: Any = None
        self.span_id2label: dict[int, str] = {}
        self.generator: Any = None
        self.calibrator: Any = None
        self.embedding_cache = EmbeddingCache()

    def _resolve_local_dir(self, repo_id: str) -> Optional[Path]:
        slug = repo_id.replace("/", "__")
        candidate = self.models_dir / slug
        if not candidate.exists() or not (candidate / "config.json").exists():
            return None
        # Do not load if an offline download is still in progress
        if any(candidate.rglob("*.incomplete")):
            return None
        return candidate

    def load_startup_models(self) -> dict[str, bool]:
        """Load available local models from models_dir without network access."""
        emb_dir = self._resolve_local_dir(settings.embedding_model)
        if emb_dir is not None:
            try:
                from sentence_transformers import SentenceTransformer

                self.embedder = SentenceTransformer(str(emb_dir), local_files_only=True)
                logger.info("model_loaded", model="embeddings", path=str(emb_dir))
            except Exception as exc:
                logger.warning("model_load_failed", model="embeddings", error=str(exc))

        rerank_dir = self._resolve_local_dir(settings.reranker_model)
        if rerank_dir is not None:
            try:
                from sentence_transformers import CrossEncoder

                self.reranker = CrossEncoder(str(rerank_dir), local_files_only=True)
                logger.info("model_loaded", model="reranker", path=str(rerank_dir))
            except Exception as exc:
                logger.warning("model_load_failed", model="reranker", error=str(exc))

        nli_dir = self._resolve_local_dir(settings.nli_model)
        if nli_dir is not None:
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self.nli_tokenizer = AutoTokenizer.from_pretrained(
                    str(nli_dir), local_files_only=True
                )
                self.nli_model = AutoModelForSequenceClassification.from_pretrained(
                    str(nli_dir), local_files_only=True
                )
                self.nli_model.eval()
                self.nli_id2label = {
                    int(k): str(v).lower()
                    for k, v in self.nli_model.config.id2label.items()
                }
                logger.info("model_loaded", model="nli", path=str(nli_dir))
            except Exception as exc:
                logger.warning("model_load_failed", model="nli", error=str(exc))

        span_dir = self._resolve_local_dir(settings.span_model)
        if span_dir is not None:
            try:
                from lettucedetect.models.inference import HallucinationDetector

                self.span_detector = HallucinationDetector(
                    method="transformer",
                    model_path=str(span_dir),
                )
                logger.info("model_loaded", model="span_detector", path=str(span_dir))
            except Exception as exc:
                logger.warning("model_load_failed", model="span_detector", error=str(exc))

        from app.services.scoring.calibrator import load_calibrator

        self.calibrator = load_calibrator(self.models_dir)
        if self.calibrator is not None:
            logger.info("calibrator_loaded")

        self._warmup()
        return self.status()

    def _warmup(self) -> None:
        """Run a tiny warmup pass at startup so first-request latency is stable."""
        try:
            if self.embedder is not None:
                self.encode(["warmup sentence"])
            if self.reranker is not None:
                self.reranker.predict([("warmup", "warmup")], show_progress_bar=False)
            if self.nli_model is not None and self.nli_tokenizer is not None:
                import torch

                enc = self.nli_tokenizer(["warmup"], ["warmup"], return_tensors="pt", truncation=True)
                with torch.no_grad():
                    _ = self.nli_model(**enc)
            if self.span_detector is not None:
                self.span_detector.predict(context=["warmup context"], answer="warmup answer", output_format="spans")
        except Exception as exc:
            logger.warning("model_warmup_warning", error=str(exc))

    def encode(self, texts: list[str]) -> Optional[np.ndarray]:
        """Encode texts with L2-normalized embeddings using the LRU cache."""
        if self.embedder is None or not texts:
            return None

        results: list[Optional[np.ndarray]] = [self.embedding_cache.get(t) for t in texts]
        missing_indices = [i for i, v in enumerate(results) if v is None]

        if missing_indices:
            missing_texts = [texts[i] for i in missing_indices]
            encoded = self.embedder.encode(
                missing_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            encoded = np.asarray(encoded, dtype="float32")
            for idx, vec in zip(missing_indices, encoded):
                self.embedding_cache.put(texts[idx], vec)
                results[idx] = vec

        return np.vstack([v for v in results if v is not None]).astype("float32")

    def status(self) -> dict[str, bool]:
        return {
            "embeddings": self.embedder is not None,
            "reranker": self.reranker is not None,
            "nli": self.nli_model is not None,
            "span_detector": self.span_detector is not None,
            "generator": self.generator is not None,
        }
