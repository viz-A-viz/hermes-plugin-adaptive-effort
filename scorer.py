"""Adaptive reasoning_effort — complexity scorer.

Scores a user message 0.0–1.0 across 7 dimensions and maps to
reasoning_effort tiers: low / high / max.

Zero API calls, pure Python heuristics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ComplexityScore:
    """Result of scoring a user message for complexity."""

    score: float          # 0.0–1.0
    effort: str           # "low" | "high" | "max"
    signals: list[str]    # human-readable reasons
    user_message: str = ""  # original message for metrics


# ── Keyword lists (EN + RU) ─────────────────────────────────────────────────

_SIMPLE_GREETINGS: set[str] = {
    "привет", "здравствуй", "здравствуйте", "добрый", "доброе", "доброй",
    "hi", "hello", "hey", "yo", "sup", "hola",
    "спасибо", "благодарю", "thanks", "thank you", "thx", "ty",
    "ок", "окей", "ok", "okay", "да", "нет", "yes", "no", "ну", "ага",
    "пока", "до свидания", "bye", "goodbye", "see you",
    "хорошо", "понятно", "ясно", "got it", "understood", "cool", "nice",
}

_SIMPLE_INDICATORS: list[str] = [
    # Russian
    "что такое", "как называется", "скажи", "расскажи", "переведи",
    "проверь", "посмотри", "покажи", "сколько", "когда", "где", "кто",
    "можешь ли", "не мог бы", "есть ли", "какой", "какая", "какое",
    # English
    "what is", "what's", "define", "explain", "tell me", "show me",
    "translate", "convert", "how many", "how much", "when is", "where is",
    "can you", "could you", "is there", "which", "who is",
]

_CODE_KEYWORDS: list[str] = [
    # Programming constructs
    "def ", "class ", "function", "import ", "from ", "return ",
    "async ", "await ", "yield ", "lambda ", "try:", "except",
    "if __name__", "print(", "console.log", "fmt.Println", "echo ",
    # Tech terms
    "api", "database", "db", "sql", "query", "migration",
    "docker", "kubernetes", "k8s", "container", "image", "pod",
    "git ", "commit", "push", "pull", "merge", "rebase", "branch",
    "python", "javascript", "typescript", "rust", "golang", "java",
    "bash", "shell", "script", "terminal", "ssh", "linux",
    "nginx", "apache", "redis", "postgres", "mongodb", "kafka",
    "http", "https", "tcp", "udp", "dns", "ssl", "tls",
    "jwt", "oauth", "token", "auth", "credential", "secret",
    # Russian code terms
    "функция", "класс", "метод", "переменная", "цикл", "массив",
    "алгоритм", "структура данных", "база данных", "запрос",
    "рефактор", "дебаг", "отладк", "тест", "юнит-тест",
]

_REASONING_MARKERS: list[str] = [
    # Russian
    "почему", "зачем", "объясни почему", "разберись", "проанализируй",
    "сравни", "в чём разница", "какой лучше", "плюсы и минусы",
    "пошагово", "шаг за шагом", "разложи", "детально",
    "оптимизируй", "улучши", "перепиши", "рефактори",
    "архитектур", "паттерн", "дизайн", "проектирован",
    "race condition", "thread safety", "потокобезопасн",
    "edge case", "граничн", "производительн", "масштабируем",
    # English
    "step by step", "think through", "analyze", "explain why",
    "compare", "difference between", "pros and cons", "trade-off",
    "optimize", "improve", "rewrite", "refactor",
    "architecture", "design pattern", "system design",
    "concurrency", "parallelism", "thread safety",
    "edge case", "boundary condition", "scalab", "performance",
    "debug", "troubleshoot", "root cause",
]

_MULTI_STEP_PATTERNS: list[str] = [
    # Russian
    "сначала", "потом", "затем", "после этого", "в конце",
    "первый", "второй", "третий", "шаг 1", "шаг 2", "шаг 3",
    "во-первых", "во-вторых", "в-третьих",
    # English
    "first", "then", "next", "after that", "finally",
    "step 1", "step 2", "step 3", "firstly", "secondly", "thirdly",
]

_COMPLEX_INDICATORS: list[str] = [
    # Russian
    "реализуй", "создай", "напиши код", "напиши скрипт", "напиши cli",
    "сделай проект", "создай систему", "разработай",
    "миграция", "мигрируй", "перепиши с нуля",
    "интеграция", "интегрируй", "подключи",
    "развёртывание", "деплой", "deploy",
    "спроектируй", "спроектируйте", "запрограммируй",
    # English
    "implement", "create", "build", "write code", "write a script",
    "develop", "architect", "design a system",
    "migrate", "rewrite from scratch",
    "integrate", "deploy", "rollout",
    "microservice", "distributed system", "event-driven",
]

# ── Regex patterns (pre-compiled) ──────────────────────────────────────────

_CODE_BLOCK_RE = re.compile(r"```")
_URL_RE = re.compile(r"https?://")
_FILE_PATH_RE = re.compile(r"(?:/[\w.-]+)+")
_QUESTION_MARK_RE = re.compile(r"\?")
_EXCLAMATION_RE = re.compile(r"!")


def score_complexity(
    user_message: str,
    conversation_history: Optional[list[dict]] = None,
) -> ComplexityScore:
    """Score the complexity of a user message.

    Returns a ComplexityScore with the final effort tier.

    Scoring dimensions:
      1. tokenCount        — short vs long prompt
      2. codePresence      — code keywords, code blocks, file paths
      3. reasoningMarkers  — "why", "analyze", "step by step", etc.
      4. technicalTerms    — architecture, distributed, encryption, etc.
      5. simpleIndicators  — greetings, simple questions
      6. multiStepPatterns — "first...then", numbered steps
      7. questionComplexity — multiple questions, open-ended
    """
    if not user_message:
        return ComplexityScore(score=0.0, effort="low", signals=["empty message"])

    msg = user_message.strip()
    msg_lower = msg.lower()
    msg_len = len(msg)
    word_count = len(msg.split())

    signals: list[str] = []
    score = 0.0

    # ── Dimension 1: Token count ──────────────────────────────────────────
    if word_count < 15:
        score -= 0.05
        signals.append(f"short ({word_count} words)")
    elif word_count > 400:
        score += 0.15
        signals.append(f"very long ({word_count} words)")
    elif word_count > 150:
        score += 0.08
        signals.append(f"long ({word_count} words)")

    # ── Dimension 2: Code presence ────────────────────────────────────────
    code_hits = 0
    for kw in _CODE_KEYWORDS:
        if kw.lower() in msg_lower:
            code_hits += 1
    if _CODE_BLOCK_RE.search(msg):
        code_hits += 3  # code block is a strong signal
    if _FILE_PATH_RE.search(msg):
        code_hits += 1

    if code_hits >= 5:
        score += 0.25
        signals.append(f"heavy code ({code_hits} hits)")
    elif code_hits >= 2:
        score += 0.15
        signals.append(f"code keywords ({code_hits})")
    elif code_hits >= 1:
        score += 0.05
        signals.append(f"light code ({code_hits})")

    # ── Dimension 3: Reasoning markers ────────────────────────────────────
    reasoning_hits = 0
    for marker in _REASONING_MARKERS:
        if marker.lower() in msg_lower:
            reasoning_hits += 1

    if reasoning_hits >= 3:
        score += 0.30
        signals.append(f"deep reasoning ({reasoning_hits} markers)")
    elif reasoning_hits >= 2:
        score += 0.20
        signals.append(f"reasoning markers ({reasoning_hits})")
    elif reasoning_hits >= 1:
        score += 0.10
        signals.append(f"some reasoning ({reasoning_hits})")

    # ── Dimension 4: Technical terms ──────────────────────────────────────
    tech_hits = 0
    for kw in _CODE_KEYWORDS:
        if kw.lower() in msg_lower:
            tech_hits += 1

    if tech_hits >= 8:
        score += 0.15
        signals.append(f"tech-heavy ({tech_hits} terms)")
    elif tech_hits >= 4:
        score += 0.08
        signals.append(f"technical ({tech_hits} terms)")

    # ── Dimension 5: Simple indicators ────────────────────────────────────
    simple_hits = 0
    for ind in _SIMPLE_INDICATORS:
        if ind.lower() in msg_lower:
            simple_hits += 1

    first_word = msg_lower.split()[0] if msg_lower.split() else ""
    if first_word in _SIMPLE_GREETINGS:
        score -= 0.20
        signals.append(f"greeting: '{first_word}'")
    elif simple_hits >= 2 and word_count < 30:
        score -= 0.10
        signals.append(f"simple question ({simple_hits} indicators)")
    elif simple_hits >= 1 and word_count < 20:
        score -= 0.05
        signals.append(f"likely simple ({simple_hits} indicator)")

    # ── Dimension 6: Multi-step patterns ──────────────────────────────────
    step_hits = 0
    for pat in _MULTI_STEP_PATTERNS:
        if pat.lower() in msg_lower:
            step_hits += 1

    if step_hits >= 3:
        score += 0.15
        signals.append(f"multi-step ({step_hits} patterns)")
    elif step_hits >= 1:
        score += 0.08
        signals.append(f"sequential ({step_hits} patterns)")

    # ── Dimension 7: Question complexity ──────────────────────────────────
    q_marks = len(_QUESTION_MARK_RE.findall(msg))
    if q_marks >= 3:
        score += 0.10
        signals.append(f"multi-question ({q_marks})")

    complex_hits = 0
    for ind in _COMPLEX_INDICATORS:
        if ind.lower() in msg_lower:
            complex_hits += 1
    if complex_hits >= 2:
        score += 0.30
        signals.append(f"explicit complex task ({complex_hits})")
    elif complex_hits >= 1:
        score += 0.15
        signals.append(f"task verb ({complex_hits})")

    # ── Conversation context boost ────────────────────────────────────────
    if conversation_history:
        recent = conversation_history[-3:] if len(conversation_history) > 3 else conversation_history
        prev_complex = any(
            any(kw in str(m.get("content", "")).lower() for kw in _COMPLEX_INDICATORS)
            for m in recent if m.get("role") == "user"
        )
        if prev_complex:
            score += 0.05
            signals.append("context: previous turn was complex")

    # ── Clamp and map to tier ────────────────────────────────────────────
    score = max(-1.0, min(1.0, score))

    if score < 0.0:
        effort = "low"
    elif score < 0.15:
        effort = "high"
    else:
        effort = "max"

    return ComplexityScore(score=score, effort=effort, signals=signals, user_message=user_message)


def format_score_log(score: ComplexityScore) -> str:
    """One-liner for logging."""
    signals_str = ", ".join(score.signals[:5]) if score.signals else "no signals"
    return f"effort={score.effort} score={score.score:+.3f} signals=[{signals_str}]"
