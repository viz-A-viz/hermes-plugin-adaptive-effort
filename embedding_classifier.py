"""Embedding-based complexity classifier.

Auto-detects the best available backend, in priority order:

1. **bge-m3** via Ollama (default, recommended)
   - 1024-dim embeddings, best accuracy
   - Requires Ollama running with bge-m3 model pulled
   - Zero Python dependencies (uses HTTP API)
   - ~50ms per prediction on Pi 5

2. **MiniLM** via sentence-transformers (lite mode)
   - 384-dim embeddings, good accuracy
   - Requires `pip install sentence-transformers numpy`
   - Model (~120MB) auto-downloads from HuggingFace Hub on first use

3. **Heuristic** scorer (fallback)
   - Pure Python, zero dependencies
   - Always available, instant

Backend selection can be configured via environment variable:
  ADAPTIVE_EFFORT_BACKEND=bge_m3|minilm|heuristic
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from pathlib import Path
from typing import Optional

try:
    from .scorer import score_complexity, ComplexityScore
except ImportError:
    from scorer import score_complexity, ComplexityScore

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).parent / "model"

# Reference embeddings — two sets, matched to their embedding model
_REFS_BGE_M3 = _MODEL_DIR / "reference_embeddings_bge_m3.npz"
_REFS_MINILM = _MODEL_DIR / "reference_embeddings.npz"

# Lazy-loaded state
_backend: str | None = None          # "bge_m3" | "minilm" | "heuristic"
_ref_embeddings: object | None = None  # np.ndarray
_ref_labels: list[str] | None = None
_loaded = False
_load_attempted = False

# Ollama config
_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
_BGE_M3_MODEL = "bge-m3"

# MiniLM model name
_MINILM_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ── Backend detection ───────────────────────────────────────────────────────

def _detect_backend() -> str:
    """Auto-detect the best available backend.

    Priority: env override > bge-m3 (Ollama) > MiniLM (sentence-transformers) > heuristic
    """
    # 1. Explicit override
    forced = os.environ.get("ADAPTIVE_EFFORT_BACKEND", "").strip().lower()
    if forced in ("bge_m3", "minilm", "heuristic"):
        logger.info("adaptive-effort: backend forced to '%s' via env", forced)
        return forced

    # 2. Try bge-m3 via Ollama
    try:
        req = json.dumps({"model": _BGE_M3_MODEL, "prompt": "ping"}).encode()
        urllib.request.urlopen(
            f"{_OLLAMA_URL}/api/embeddings", req, timeout=15
        ).read()
        if _REFS_BGE_M3.exists():
            return "bge_m3"
    except Exception:
        pass

    # 3. Try MiniLM via sentence-transformers
    try:
        import sentence_transformers  # noqa: F401
        import numpy  # noqa: F401
        if _REFS_MINILM.exists():
            return "minilm"
    except ImportError:
        pass

    # 4. Fallback
    return "heuristic"


# ── bge-m3 via Ollama ───────────────────────────────────────────────────────

def _ollama_embed(text: str) -> list[float] | None:
    """Get embedding from bge-m3 via Ollama HTTP API."""
    try:
        req = json.dumps({"model": _BGE_M3_MODEL, "prompt": text}).encode()
        resp = urllib.request.urlopen(
            f"{_OLLAMA_URL}/api/embeddings", req, timeout=10
        ).read()
        return json.loads(resp).get("embedding")
    except Exception as exc:
        logger.warning("adaptive-effort: Ollama embed failed: %s", exc)
        return None


def _load_bge_m3() -> bool:
    """Load bge-m3 reference embeddings."""
    import numpy as np
    global _ref_embeddings, _ref_labels

    if not _REFS_BGE_M3.exists():
        logger.warning(
            "adaptive-effort: %s not found, falling back",
            _REFS_BGE_M3.name,
        )
        return False

    data = np.load(_REFS_BGE_M3, allow_pickle=True)
    emb = data["embeddings"].astype(np.float32)
    # Normalize for cosine similarity
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    _ref_embeddings = emb / np.where(norms == 0, 1, norms)
    _ref_labels = [str(l) for l in data["labels"]]

    logger.info(
        "adaptive-effort: bge-m3 backend loaded "
        "(%d references, %d-dim)",
        len(_ref_labels), _ref_embeddings.shape[1],
    )
    return True


# ── MiniLM via sentence-transformers ────────────────────────────────────────

_st_model = None  # type: ignore


def _load_minilm() -> bool:
    """Load MiniLM model and reference embeddings."""
    import numpy as np
    global _st_model, _ref_embeddings, _ref_labels

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.info(
            "adaptive-effort: sentence-transformers not installed, "
            "falling back to heuristic"
        )
        return False

    if not _REFS_MINILM.exists():
        logger.warning(
            "adaptive-effort: %s not found, falling back to heuristic",
            _REFS_MINILM.name,
        )
        return False

    try:
        _st_model = SentenceTransformer(_MINILM_MODEL)
        data = np.load(_REFS_MINILM, allow_pickle=True)
        emb = data["embeddings"].astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        _ref_embeddings = emb / np.where(norms == 0, 1, norms)
        _ref_labels = [str(l) for l in data["labels"]]

        logger.info(
            "adaptive-effort: MiniLM backend loaded "
            "(%d references, %d-dim)",
            len(_ref_labels), _ref_embeddings.shape[1],
        )
        return True
    except Exception as exc:
        logger.warning(
            "adaptive-effort: MiniLM load failed: %s, falling back to heuristic",
            exc,
        )
        return False


# ── Unified init ────────────────────────────────────────────────────────────

def _ensure_loaded() -> bool:
    """Detect and load the best available backend. Called once."""
    global _backend, _loaded, _load_attempted

    if _loaded:
        return True
    if _load_attempted:
        return False
    _load_attempted = True

    _backend = _detect_backend()

    if _backend == "bge_m3":
        _loaded = _load_bge_m3()
        if not _loaded:
            _backend = "minilm"  # try next
    if _backend == "minilm":
        _loaded = _load_minilm()
        if not _loaded:
            _backend = "heuristic"

    if _backend == "heuristic":
        logger.info("adaptive-effort: using heuristic scorer (zero deps)")
        _loaded = True  # always works

    return True


# ── Embedding ───────────────────────────────────────────────────────────────

def _embed(text: str) -> list[float] | None:
    """Get embedding from the active backend."""
    if _backend == "bge_m3":
        return _ollama_embed(text)
    elif _backend == "minilm" and _st_model is not None:
        return _st_model.encode(
            [text], normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()
    return None


# ── Classification ──────────────────────────────────────────────────────────

def classify_complexity(user_message: str) -> ComplexityScore:
    """Classify message complexity using best available backend.

    Returns ComplexityScore with effort tier.
    """
    if not user_message:
        return ComplexityScore(
            score=0.0, effort="low", signals=["empty"], user_message=""
        )

    # Ensure backend is loaded
    if not _ensure_loaded():
        return score_complexity(user_message)

    # Heuristic fallback
    if _backend == "heuristic":
        return score_complexity(user_message)

    # Embedding-based classification
    try:
        import numpy as np

        emb_vec = _embed(user_message)
        if emb_vec is None:
            return score_complexity(user_message)

        emb_arr = np.array(emb_vec, dtype=np.float32)
        # Normalize query embedding
        norm = np.linalg.norm(emb_arr)
        if norm > 0:
            emb_arr = emb_arr / norm

        # Cosine similarity against references
        scores = _ref_embeddings @ emb_arr

        # Aggregate per tier (average of top-3)
        tier_scores: dict[str, list[float]] = {"low": [], "high": [], "max": []}
        for i, score_val in enumerate(scores):
            tier_scores[_ref_labels[i]].append(float(score_val))

        avg_scores = {
            t: float(np.mean(s)) if s else 0.0
            for t, s in tier_scores.items()
        }

        best_tier = max(avg_scores, key=avg_scores.get)
        best_score = avg_scores[best_tier]

        # Margin check: if top-2 tiers are too close, default to high
        sorted_scores = sorted(avg_scores.values(), reverse=True)
        if len(sorted_scores) >= 2:
            margin = sorted_scores[0] - sorted_scores[1]
            if margin < 0.03:
                best_tier = "high"
                best_score = avg_scores.get("high", 0.0)

        # Map cosine score to our score range
        if best_tier == "low":
            mapped_score = -0.25 if best_score > 0.5 else -0.05
        elif best_tier == "high":
            mapped_score = 0.05 if best_score > 0.5 else 0.0
        else:  # max
            mapped_score = 0.20 if best_score > 0.5 else 0.15

        signals = [
            f"backend:{_backend}",
            f"tier:{best_tier}",
            f"cosine={best_score:.3f}",
            f"low={avg_scores.get('low', 0):.2f}",
            f"high={avg_scores.get('high', 0):.2f}",
            f"max={avg_scores.get('max', 0):.2f}",
        ]

        return ComplexityScore(
            score=mapped_score,
            effort=best_tier,
            signals=signals,
            user_message=user_message,
        )

    except Exception as exc:
        logger.warning(
            "adaptive-effort: %s classification failed: %s, falling back",
            _backend, exc,
        )
        return score_complexity(user_message)
