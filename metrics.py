"""Per-request metrics for adaptive-effort.

Writes JSONL to ~/.hermes/logs/adaptive-effort.jsonl — one line per
routing decision, with full context for offline analysis and tuning.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_LOG_DIR = Path.home() / ".hermes" / "logs"
_LOG_FILE = _LOG_DIR / "adaptive-effort.jsonl"
_MAX_MESSAGE_LEN = 500  # truncate long messages in log


def _ensure_log_dir() -> None:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


def write_metric(
    *,
    session_id: str,
    user_message: str,
    score: float,
    effort: str,
    signals: list[str],
    model: str,
    base_url: str,
    user_override: bool,
    injected: bool,
    conversation_len: int = 0,
) -> None:
    """Append one routing decision to the JSONL metrics file."""
    try:
        _ensure_log_dir()
        entry = {
            "ts": time.time(),
            "iso": datetime.now(timezone.utc).astimezone().isoformat(),
            "session_id": session_id,
            "user_message": user_message[:_MAX_MESSAGE_LEN],
            "msg_len": len(user_message),
            "word_count": len(user_message.split()),
            "score": round(score, 4),
            "effort": effort,
            "signals": signals,
            "model": model,
            "base_url": base_url,
            "user_override": user_override,
            "injected": injected,
            "conversation_len": conversation_len,
        }
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning("adaptive-effort: failed to write metric: %s", exc)


def read_metrics(
    *,
    limit: Optional[int] = None,
    effort_filter: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Read metrics from the JSONL file, newest first."""
    if not _LOG_FILE.exists():
        return []
    entries = []
    with open(_LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if effort_filter and entry.get("effort") != effort_filter:
                    continue
                entries.append(entry)
            except json.JSONDecodeError:
                continue
    entries.reverse()  # newest first
    if limit:
        entries = entries[:limit]
    return entries


def metrics_summary() -> dict[str, Any]:
    """Quick summary stats from all metrics."""
    entries = read_metrics()
    if not entries:
        return {"total": 0}

    efforts = {}
    total_score = 0.0
    for e in entries:
        eff = e.get("effort", "unknown")
        efforts[eff] = efforts.get(eff, 0) + 1
        total_score += e.get("score", 0.0)

    return {
        "total": len(entries),
        "efforts": efforts,
        "avg_score": round(total_score / len(entries), 4),
        "first": entries[-1].get("iso") if entries else None,
        "last": entries[0].get("iso") if entries else None,
    }
