"""Security, sanitization, and rate limiting package."""

from __future__ import annotations

import re

from app.security.rate_limiter import SQLiteRateLimiter

__all__ = [
    "SQLiteRateLimiter",
    "normalize_log_text",
    "redact_secrets",
    "strip_ansi_codes",
]

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
TIMESTAMP_PREFIX_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)\s+(?P<body>.*)$"
)

SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_GITHUB_PAT]"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), "[REDACTED_GOOGLE_API_KEY]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_ACCESS_KEY]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1[REDACTED_BEARER_TOKEN]"),
    (
        re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
        r"\1=[REDACTED_SECRET]",
    ),
)

PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt\s*:", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+in\s+developer\s+mode", re.IGNORECASE),
)


def redact_secrets(text: str) -> str:
    """Redact common API keys, tokens, and credentials from untrusted text."""
    sanitized = text
    for pattern, replacement in SECRET_REDACTION_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def strip_ansi_codes(text: str) -> str:
    """Remove terminal color and cursor control escape sequences."""
    return ANSI_ESCAPE_RE.sub("", text)


def normalize_log_text(raw_log: str) -> tuple[str, list[str | None], bool]:
    """Normalize line endings, strip ANSI codes, redact secrets, and extract line timestamps."""
    cleaned = strip_ansi_codes(raw_log.replace("\r\n", "\n").replace("\r", "\n"))
    cleaned = redact_secrets(cleaned)
    injection_detected = any(p.search(cleaned) for p in PROMPT_INJECTION_PATTERNS)

    timestamps: list[str | None] = []
    normalized_lines: list[str] = []
    for line in cleaned.split("\n"):
        m = TIMESTAMP_PREFIX_RE.match(line)
        if m:
            timestamps.append(m.group("ts"))
            normalized_lines.append(m.group("body"))
        else:
            timestamps.append(None)
            normalized_lines.append(line)

    return "\n".join(normalized_lines), timestamps, injection_detected
