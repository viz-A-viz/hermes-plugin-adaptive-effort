"""adaptive-effort — universal per-message reasoning_effort.

Scores each user message for complexity (pure Python, zero API calls) and
injects the appropriate reasoning control into the API request.

Single-point: wraps ``ChatCompletionsTransport.build_kwargs`` where both
``messages`` and the API kwargs dict are available in the same call.

Supported model families:

  Kimi K3          → reasoning_effort: low / high / max
  GLM-5.2 (Z.AI)   → reasoning_effort: high / max (low = thinking off)
  GLM-4.5+         → thinking: enabled (complex) / disabled (simple)
  OpenAI GPT-5+    → reasoning_effort: minimal / medium / high
  DeepSeek V4      → reasoning_effort: high / max (low = thinking off)
  Grok 4+          → reasoning.effort: low / high
  Gemini 2.5       → thinkingBudget: 128 / 8192 / 24576
  Gemini 3+        → thinkingLevel: low / medium / high
  Qwen 3+          → enable_thinking: false / true

Only activates when the user hasn't explicitly set /reasoning.
"""

from __future__ import annotations

import logging
from typing import Any

try:
    from .scorer import format_score_log, score_complexity
    from .embedding_classifier import classify_complexity
    from .metrics import write_metric
except ImportError:
    # Allow direct execution (tests, standalone scripts) when the plugin
    # directory has a hyphen (not a valid Python package name)
    from scorer import format_score_log, score_complexity
    from embedding_classifier import classify_complexity
    from metrics import write_metric

logger = logging.getLogger(__name__)


# ── Config default detection ────────────────────────────────────────────────

def _get_config_default_effort() -> str | None:
    """Read agent.reasoning_effort from config.yaml.

    Used to distinguish 'user explicitly set effort' from 'config default'.
    If reasoning_config.effort matches the config default, we treat it as
    'no user preference' and override adaptively.  If it differs, the user
    explicitly set it via /reasoning — respect it.
    """
    try:
        import yaml
        from hermes_constants import get_hermes_home
        cfg_path = get_hermes_home() / "config.yaml"
        if not cfg_path.exists():
            return None
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        effort = cfg.get("agent", {}).get("reasoning_effort")
        return str(effort).strip().lower() if effort else None
    except Exception:
        return None


# Cache the config default — read once at plugin load, not per request
_CONFIG_DEFAULT_EFFORT: str | None = None


def _get_config_default() -> str | None:
    global _CONFIG_DEFAULT_EFFORT
    if _CONFIG_DEFAULT_EFFORT is None:
        _CONFIG_DEFAULT_EFFORT = _get_config_default_effort()
    return _CONFIG_DEFAULT_EFFORT


# ── Model family detection ──────────────────────────────────────────────────

def _model_family(model: str) -> str:
    """Return model family, or '' to skip (unsupported / no reasoning)."""
    m = (model or "").lower()

    # Kimi / Moonshot
    if m in {"k3", "kimi-for-coding", "kimi-for-coding-highspeed"} or "kimi" in m or "moonshot" in m:
        return "kimi"

    # GLM-5.2
    if any(t in m for t in ("glm-5.2", "glm-5-2", "glm-5p2", "glm5.2")):
        return "glm52"

    # GLM 4.5+ (4.5, 4.6, 4.7, 5, 5.1 — excluding 5.2 handled above)
    if "glm-" in m:
        for prefix in ("glm-5.1", "glm-5-1", "glm-4.7", "glm-4.6", "glm-4.5"):
            if prefix in m:
                return "glm45"
        # Catch-all GLM-5.x (non-5.2)
        if any(t in m for t in ("glm-5", "glm5")) and "5.2" not in m and "5-2" not in m:
            return "glm45"

    # OpenAI GPT-5+ (reasoning models: gpt-5, gpt-5-mini, gpt-5-nano, o3, o4, o5)
    if any(t in m for t in ("gpt-5", "o3", "o4", "o5")):
        if "non-reasoning" not in m:
            return "openai"
        return ""

    # DeepSeek V4
    if "deepseek" in m and ("v4" in m or "r2" in m):
        return "deepseek"
    # Also catch deepseek-reasoner, deepseek-chat (V4 aliases)
    if "deepseek" in m and any(t in m for t in ("reasoner", "chat", "v4")):
        return "deepseek"

    # Grok 4+ (reasoning models)
    if "grok" in m and any(t in m for t in ("grok-4", "grok4")):
        if "non-reasoning" not in m:
            return "grok"

    # Gemini 2.5 (thinkingBudget)
    if "gemini" in m and ("2.5" in m or "2-5" in m):
        return "gemini25"

    # Gemini 3+ (thinkingLevel)
    if "gemini" in m and ("gemini-3" in m or "gemini3" in m):
        return "gemini3"

    # Qwen 3+ (DashScope / OpenAI-compatible)
    if "qwen" in m and ("qwen3" in m or "qwen-3" in m or "qwen3p" in m):
        return "qwen"

    return ""


# ── Effort injection per family ─────────────────────────────────────────────

def _ensure_extra_body(api_kwargs: dict) -> dict:
    """Get or create the extra_body dict."""
    eb = api_kwargs.get("extra_body")
    if not isinstance(eb, dict):
        eb = {}
        api_kwargs["extra_body"] = eb
    return eb


def _inject_effort(api_kwargs: dict, family: str, effort: str) -> None:
    """Inject the appropriate reasoning control into api_kwargs dict.

    Mutates the dict in place. Each family has its own param shape.
    """
    eb = _ensure_extra_body(api_kwargs)

    if family == "kimi":
        # Top-level reasoning_effort + extra_body.thinking toggle
        if effort == "low":
            eb["thinking"] = {"type": "disabled"}
            api_kwargs.pop("reasoning_effort", None)
        else:
            api_kwargs["reasoning_effort"] = effort  # high / max
            eb["thinking"] = {"type": "enabled"}

    elif family == "glm52":
        # GLM-5.2: low = thinking off, high/max = reasoning_effort
        if effort == "low":
            eb["thinking"] = {"type": "disabled"}
            api_kwargs.pop("reasoning_effort", None)
        else:
            api_kwargs["reasoning_effort"] = effort
            eb.pop("thinking", None)

    elif family == "glm45":
        # GLM-4.5+: thinking toggle only
        thinking_on = effort in ("high", "max")
        eb["thinking"] = {"type": "enabled" if thinking_on else "disabled"}
        api_kwargs.pop("reasoning_effort", None)

    elif family == "openai":
        # OpenAI GPT-5+: top-level reasoning_effort with different values
        openai_map = {"low": "minimal", "high": "medium", "max": "high"}
        api_kwargs["reasoning_effort"] = openai_map.get(effort, "medium")

    elif family == "deepseek":
        # DeepSeek V4: reasoning_effort + thinking toggle
        if effort == "low":
            eb["thinking"] = {"type": "disabled"}
            api_kwargs.pop("reasoning_effort", None)
        else:
            eb["thinking"] = {"type": "enabled"}
            api_kwargs["reasoning_effort"] = effort  # high / max

    elif family == "grok":
        # Grok 4+: extra_body.reasoning = {enabled, effort}
        # Grok supports low/medium/high, cannot disable reasoning
        grok_effort = "high" if effort in ("high", "max") else "low"
        eb["reasoning"] = {"enabled": True, "effort": grok_effort}

    elif family == "gemini25":
        # Gemini 2.5: thinkingBudget (int token count)
        budget_map = {"low": 128, "high": 8192, "max": 24576}
        budget = budget_map.get(effort, 8192)
        # Check if we need the OpenAI-compatible nested path
        existing_google = eb.get("extra_body", {}).get("google")
        if isinstance(existing_google, dict):
            existing_google["thinking_config"] = {"thinkingBudget": budget}
            eb["extra_body"]["google"] = existing_google
        else:
            eb["thinking_config"] = {"thinkingBudget": budget}

    elif family == "gemini3":
        # Gemini 3+: thinkingLevel (string)
        level_map = {"low": "low", "high": "medium", "max": "high"}
        level = level_map.get(effort, "medium")
        existing_google = eb.get("extra_body", {}).get("google")
        if isinstance(existing_google, dict):
            existing_google["thinking_config"] = {"thinkingLevel": level}
            eb["extra_body"]["google"] = existing_google
        else:
            eb["thinking_config"] = {"thinkingLevel": level}

    elif family == "qwen":
        # Qwen 3+: enable_thinking boolean
        thinking_on = effort in ("high", "max")
        eb["enable_thinking"] = thinking_on


# ── Message extraction ──────────────────────────────────────────────────────

def _extract_last_user_message(messages: list[dict]) -> str:
    """Get the text content of the last user message.

    Strips system-injected prefixes (cron delivery header, etc.) so the
    scorer sees the actual task, not the wrapper.
    """
    for msg in reversed(messages or []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts = [
                p.get("text", "") for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            text = " ".join(parts)
        else:
            continue

        # Strip cron delivery header — it's boilerplate, not the task
        if text.startswith("[IMPORTANT: You are running as a scheduled cron job"):
            close_idx = text.find("]\n\n")
            if close_idx != -1:
                text = text[close_idx + 3:]

        return text
    return ""


# ── Patch ───────────────────────────────────────────────────────────────────

def _make_patched_build_kwargs(original_method):
    """Wrap build_kwargs to inject adaptive reasoning_effort."""

    def patched_build_kwargs(self, *, model="", messages=None, **kwargs):
        # Call the original method first
        result = original_method(
            self, model=model, messages=messages, **kwargs,
        )

        # Check if this model supports adaptive effort
        family = _model_family(model)
        if not family:
            return result

        # Respect user's explicit /reasoning choice — but only if it differs
        # from the config default.  If effort == config default, it's not an
        # explicit user choice — override adaptively.
        reasoning_config = kwargs.get("reasoning_config")
        if reasoning_config and isinstance(reasoning_config, dict):
            user_effort = (reasoning_config.get("effort") or "").strip().lower()
            if user_effort and user_effort in {"low", "medium", "high", "max", "xhigh", "minimal", "none"}:
                config_default = _get_config_default()
                if user_effort != config_default:
                    return result  # user explicitly set a different effort
                # effort == config default → not an explicit choice, continue
            if reasoning_config.get("enabled") is False:
                return result  # user disabled thinking

        # Score the last user message
        user_message = _extract_last_user_message(messages or [])
        if not user_message:
            return result

        score = classify_complexity(user_message)

        # Inject into the result dict
        if isinstance(result, dict):
            _inject_effort(result, family, score.effort)

        # Write metrics
        session_id = str(kwargs.get("session_id") or "")[:64]
        write_metric(
            session_id=session_id,
            user_message=user_message,
            score=score.score,
            effort=score.effort,
            signals=score.signals,
            model=model,
            base_url=str(kwargs.get("base_url") or "")[:80],
            user_override=False,
            injected=True,
            conversation_len=len(messages) if messages else 0,
        )

        logger.info(
            "adaptive-effort: %s | model=%s family=%s",
            format_score_log(score), model, family,
        )

        return result

    return patched_build_kwargs


# ── Plugin registration ─────────────────────────────────────────────────────

def register(ctx) -> None:
    """Register the plugin with Hermes."""
    try:
        from agent.transports.chat_completions import ChatCompletionsTransport
    except ImportError:
        logger.warning(
            "adaptive-effort: ChatCompletionsTransport not found, "
            "adaptive effort disabled"
        )
        return

    original = ChatCompletionsTransport.build_kwargs
    ChatCompletionsTransport.build_kwargs = _make_patched_build_kwargs(original)

    logger.info(
        "adaptive-effort: registered — adaptive reasoning for "
        "Kimi K3, GLM-5.2/4.5+, OpenAI GPT-5+, DeepSeek V4, "
        "Grok 4+, Gemini 2.5/3+, Qwen 3+"
    )
