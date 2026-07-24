"""Tests for adaptive-effort plugin."""
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path
import importlib.util
import sys

# Add plugin dir to path
sys.path.insert(0, str(Path(__file__).parent))

from scorer import score_complexity, ComplexityScore, format_score_log

# Load __init__.py as a standalone module (it has dual relative/absolute imports)
_spec = importlib.util.spec_from_file_location(
    "adaptive_effort_init", Path(__file__).parent / "__init__.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

_model_family = _mod._model_family
_inject_effort = _mod._inject_effort
_extract_last_user_message = _mod._extract_last_user_message
_ensure_extra_body = _mod._ensure_extra_body
_make_patched_build_kwargs = _mod._make_patched_build_kwargs


# ── _model_family ────────────────────────────────────────────────────────────

class TestModelFamily:
    @pytest.mark.parametrize("model,expected", [
        # Kimi
        ("k3", "kimi"),
        ("kimi-for-coding", "kimi"),
        ("moonshot-v1-128k", "kimi"),
        # GLM-5.2
        ("glm-5.2", "glm52"),
        ("glm-5-2", "glm52"),
        # GLM-4.5+
        ("glm-4.5", "glm45"),
        ("glm-4.6-flash", "glm45"),
        ("glm-4.7", "glm45"),
        ("glm-5.1", "glm45"),
        # OpenAI
        ("gpt-5", "openai"),
        ("gpt-5-mini", "openai"),
        ("o3", "openai"),
        ("o4-mini", "openai"),
        # DeepSeek
        ("deepseek-v4-pro", "deepseek"),
        ("deepseek-reasoner", "deepseek"),
        ("deepseek-chat", "deepseek"),
        # Grok
        ("grok-4", "grok"),
        ("grok-4.5", "grok"),
        # Gemini
        ("gemini-2.5-flash", "gemini25"),
        ("gemini-2.5-pro", "gemini25"),
        ("gemini-3-pro", "gemini3"),
        # Qwen
        ("qwen3-235b-a22b", "qwen"),
        ("qwen-3-7b", "qwen"),
        ("qwen3p7-plus", "qwen"),
        # Unknown
        ("llama-3", ""),
        ("mistral-large", ""),
        ("claude-sonnet-4", ""),
    ])
    def test_detection(self, model, expected):
        assert _model_family(model) == expected

    def test_non_reasoning_skipped(self):
        assert _model_family("grok-4-non-reasoning") == ""


# ── _inject_effort ──────────────────────────────────────────────────────────

class TestInjectEffort:
    def _fresh_kwargs(self):
        return {"model": "test", "messages": [], "extra_body": {}}

    def test_kimi_low(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "kimi", "low")
        assert kw["extra_body"]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in kw

    def test_kimi_high(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "kimi", "high")
        assert kw["reasoning_effort"] == "high"
        assert kw["extra_body"]["thinking"] == {"type": "enabled"}

    def test_kimi_max(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "kimi", "max")
        assert kw["reasoning_effort"] == "max"

    def test_openai_mapping(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "openai", "low")
        assert kw["reasoning_effort"] == "minimal"
        kw = self._fresh_kwargs()
        _inject_effort(kw, "openai", "high")
        assert kw["reasoning_effort"] == "medium"
        kw = self._fresh_kwargs()
        _inject_effort(kw, "openai", "max")
        assert kw["reasoning_effort"] == "high"

    def test_deepseek_low(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "deepseek", "low")
        assert kw["extra_body"]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in kw

    def test_deepseek_high(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "deepseek", "high")
        assert kw["reasoning_effort"] == "high"
        assert kw["extra_body"]["thinking"] == {"type": "enabled"}

    def test_grok_low(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "grok", "low")
        assert kw["extra_body"]["reasoning"] == {"enabled": True, "effort": "low"}

    def test_grok_max(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "grok", "max")
        assert kw["extra_body"]["reasoning"] == {"enabled": True, "effort": "high"}

    def test_gemini25_low(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "gemini25", "low")
        assert kw["extra_body"]["thinking_config"]["thinkingBudget"] == 128

    def test_gemini25_max(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "gemini25", "max")
        assert kw["extra_body"]["thinking_config"]["thinkingBudget"] == 24576

    def test_gemini3_levels(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "gemini3", "low")
        assert kw["extra_body"]["thinking_config"]["thinkingLevel"] == "low"
        kw = self._fresh_kwargs()
        _inject_effort(kw, "gemini3", "max")
        assert kw["extra_body"]["thinking_config"]["thinkingLevel"] == "high"

    def test_qwen_thinking_toggle(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "qwen", "low")
        assert kw["extra_body"]["enable_thinking"] is False
        kw = self._fresh_kwargs()
        _inject_effort(kw, "qwen", "max")
        assert kw["extra_body"]["enable_thinking"] is True

    def test_glm45_thinking_only(self):
        kw = self._fresh_kwargs()
        _inject_effort(kw, "glm45", "low")
        assert kw["extra_body"]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in kw
        kw = self._fresh_kwargs()
        _inject_effort(kw, "glm45", "max")
        assert kw["extra_body"]["thinking"] == {"type": "enabled"}

    def test_gemini25_openai_compat_nested(self):
        """Gemini via OpenAI-compatible base_url needs nested google key."""
        kw = self._fresh_kwargs()
        kw["extra_body"]["extra_body"] = {"google": {"existing": True}}
        _inject_effort(kw, "gemini25", "high")
        assert kw["extra_body"]["extra_body"]["google"]["thinking_config"]["thinkingBudget"] == 8192
        # Existing google key preserved
        assert kw["extra_body"]["extra_body"]["google"]["existing"] is True


# ── _extract_last_user_message ──────────────────────────────────────────────

class TestExtractUserMessage:
    def test_simple(self):
        msgs = [{"role": "user", "content": "hello world"}]
        assert _extract_last_user_message(msgs) == "hello world"

    def test_last_user(self):
        msgs = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second"},
        ]
        assert _extract_last_user_message(msgs) == "second"

    def test_multimodal_content(self):
        msgs = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": "..."},
            ]
        }]
        assert _extract_last_user_message(msgs) == "describe this"

    def test_cron_header_stripped(self):
        msgs = [{
            "role": "user",
            "content": "[IMPORTANT: You are running as a scheduled cron job]\n\nDo the thing"
        }]
        assert _extract_last_user_message(msgs) == "Do the thing"

    def test_empty_messages(self):
        assert _extract_last_user_message([]) == ""

    def test_no_user_messages(self):
        assert _extract_last_user_message([{"role": "assistant", "content": "hi"}]) == ""


# ── Scorer ──────────────────────────────────────────────────────────────────

class TestScorer:
    def test_greeting_is_low(self):
        score = score_complexity("привет")
        assert score.effort == "low"

    def test_simple_question_is_low(self):
        score = score_complexity("what is docker?")
        assert score.effort == "low"

    def test_complex_task_is_max(self):
        score = score_complexity(
            "Implement a microservice architecture with event-driven communication, "
            "step by step design the system, analyze trade-offs, and optimize for scalability. "
            "Consider concurrency, thread safety, and edge cases."
        )
        assert score.effort == "max"

    def test_code_task_is_high(self):
        score = score_complexity(
            "Write a Python script that connects to a database, runs a SQL query, "
            "and returns results as JSON. Use docker for deployment."
        )
        assert score.effort in ("high", "max")

    def test_empty_message(self):
        score = score_complexity("")
        assert score.effort == "low"
        assert "empty" in score.signals[0].lower()

    def test_embedding_classifier_autodetect(self):
        """Test that auto-detection picks the best available backend."""
        import importlib
        from embedding_classifier import _detect_backend, _ensure_loaded, _backend

        # Should detect something
        backend = _detect_backend()
        assert backend in ("bge_m3", "minilm", "heuristic")

        # Should load without errors
        assert _ensure_loaded() is True


# ── Integration: full build_kwargs mock ─────────────────────────────────────

class TestIntegrationMock:
    """Test the patched build_kwargs end-to-end with a mock."""

    def _make_mock_transport(self):
        """Create a mock transport with a simple build_kwargs."""
        class MockTransport:
            def build_kwargs(self, *, model="", messages=None, **kwargs):
                return {
                    "model": model,
                    "messages": messages or [],
                    "extra_body": {},
                }
        return MockTransport()

    def test_simple_message_gets_low(self):
        transport = self._make_mock_transport()
        original = type(transport).build_kwargs
        patched = _make_patched_build_kwargs(original)

        result = patched(
            transport,
            model="k3",
            messages=[{"role": "user", "content": "привет"}],
        )
        assert result["extra_body"]["thinking"] == {"type": "disabled"}

    def test_complex_message_gets_max(self):
        transport = self._make_mock_transport()
        original = type(transport).build_kwargs
        patched = _make_patched_build_kwargs(original)

        result = patched(
            transport,
            model="k3",
            messages=[{
                "role": "user",
                "content": "Implement and deploy a distributed microservice system. "
                           "Analyze trade-offs, optimize for scalability, handle concurrency."
            }],
        )
        assert result["reasoning_effort"] == "max"

    def test_user_override_respected(self):
        """When user explicitly set /reasoning, plugin backs off."""
        transport = self._make_mock_transport()
        original = type(transport).build_kwargs
        patched = _make_patched_build_kwargs(original)

        result = patched(
            transport,
            model="k3",
            messages=[{"role": "user", "content": "привет"}],
            reasoning_config={"effort": "max"},
        )
        # Should NOT override — user set max explicitly
        assert result.get("reasoning_effort") != "low"
