"""Safe, short explanations of Gemini API error responses.

Only Google's machine-readable status and reason codes (such as ``INVALID_ARGUMENT`` or
``API_KEY_INVALID``) are ever reported: the free-text message and the rest of the body are
not, so nothing from the request (the key included) can be echoed back to a client.
"""

from __future__ import annotations

import hashlib
import re

import httpx

_CODE = re.compile(r"[A-Z][A-Z0-9_]{2,63}")

# What an operator should check, for the reasons that point at configuration.
_HINTS = {
    "API_KEY_INVALID": "GEMINI_API_KEY was rejected by Google; check its value",
    "API_KEY_EXPIRED": "GEMINI_API_KEY has expired; create a new key",
    "API_KEY_SERVICE_BLOCKED": "GEMINI_API_KEY is not allowed to use the Gemini API",
    "API_KEY_HTTP_REFERRER_BLOCKED": "GEMINI_API_KEY has referrer restrictions; use a server key",
    "API_KEY_IP_ADDRESS_BLOCKED": "GEMINI_API_KEY has IP restrictions that block this server",
    "SERVICE_DISABLED": "the Generative Language API is disabled for this key's project",
    "FAILED_PRECONDITION": "the Gemini API is not available for this key or region",
    "RESOURCE_EXHAUSTED": "Gemini quota or rate limit exhausted",
    "NOT_FOUND": "the configured Gemini model was not found; check GEMINI_MODEL",
    "PERMISSION_DENIED": "GEMINI_API_KEY is not permitted to use this model",
}


def key_fingerprint(key: str) -> str:
    """Enough to tell two keys apart in a log, never enough to use one.

    Compare with a known-good key using the same formula: length, first three characters and
    the first 8 hex digits of SHA-256 of the key as configured (after trimming whitespace).
    """
    trimmed = key.strip()
    if not trimmed:
        return "not set"
    digest = hashlib.sha256(trimmed.encode("utf-8")).hexdigest()[:8]
    warnings = []
    if trimmed[0] in "\"'" or trimmed[-1] in "\"'":
        warnings.append("wrapped in quotes")
    if "=" in trimmed:
        warnings.append("contains '=' (was NAME=value pasted as the value?)")
    if any(c.isspace() for c in trimmed):
        warnings.append("contains whitespace")
    note = f"; WARNING: {', '.join(warnings)}" if warnings else ""
    return f"length={len(trimmed)} starts={trimmed[:3]!r} sha256[:8]={digest}{note}"


def gemini_code(value: object) -> str:
    """One of Google's machine-readable codes (e.g. ``MAX_TOKENS``), or ``"unknown"``."""
    return value if isinstance(value, str) and _CODE.fullmatch(value) else "unknown"


def gemini_error_detail(response: httpx.Response) -> str:
    """A suffix such as `` (API_KEY_INVALID: GEMINI_API_KEY was rejected ...)``, or ``""``."""
    try:
        error = response.json().get("error", {})
    except (ValueError, AttributeError):
        return ""
    if not isinstance(error, dict):
        return ""
    codes: list[str] = []
    details = error.get("details")
    for item in details if isinstance(details, list) else []:
        reason = item.get("reason") if isinstance(item, dict) else None
        if isinstance(reason, str) and _CODE.fullmatch(reason):
            codes.append(reason)
    status = error.get("status")
    if isinstance(status, str) and _CODE.fullmatch(status):
        codes.append(status)
    codes = list(dict.fromkeys(codes))
    if not codes:
        return ""
    hint = next((_HINTS[c] for c in codes if c in _HINTS), "")
    return f" ({codes[0]}{': ' + hint if hint else ''})"
