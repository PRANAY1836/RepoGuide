"""Answer providers: the interface and the Gemini ``generateContent`` implementation."""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

import httpx

from app.errors import RepoGuideError
from app.gemini_errors import gemini_code, gemini_error_detail
from app.qa.models import RawAnswer

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_MAX_ATTEMPTS = 3
_MODEL_NAME = re.compile(r"[A-Za-z0-9._-]+")
_FENCED_OBJECT = re.compile(r"```(?:json)?\s*(?=\{)", re.IGNORECASE)
_MERMAID_BLOCK = re.compile(
    r"(?:\\n)*[ \t]*```[ \t]*mermaid.*?(?:```(?:\\n)*|\Z)", re.DOTALL | re.IGNORECASE
)
_LABEL_OR_ESCAPED_NEWLINE = re.compile(r'("[^"\n]*")|\\n')
_DECODER = json.JSONDecoder(strict=False)  # accepts raw newlines and tabs inside strings


class AnswerProvider(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, object] | None = None,
    ) -> RawAnswer: ...

    @property
    def is_configured(self) -> bool:
        """Whether generate_answer can be attempted at all (e.g. an API key is set)."""
        return True


def _error(message: str, code: str = "ANSWER_FAILED") -> RepoGuideError:
    return RepoGuideError(message, code=code, status_code=503)


def _unusable(problem: str, finish_reason: str, chars: int, message: str) -> RepoGuideError:
    """Log why a reply was refused, without any of its text, and build the client's error."""
    logger.warning(
        "Gemini reply unusable: %s; finishReason=%s; chars=%d", problem, finish_reason, chars
    )
    if finish_reason == "MAX_TOKENS":
        return _error(
            "Gemini's answer was cut off at its output limit. Ask a narrower question.",
            code="ANSWER_TRUNCATED",
        )
    return _error(message)


def _restore_diagram_newlines(answer: str) -> str:
    """Turn a literal ``\\n`` in or next to a Mermaid block back into a line break.

    Gemini sometimes escapes these twice, and then the fence is not on a line of its own and the
    diagram cannot be drawn. Quoted labels are left alone: there ``\\n`` can be deliberate.
    """
    return _MERMAID_BLOCK.sub(
        lambda block: _LABEL_OR_ESCAPED_NEWLINE.sub(lambda m: m[1] or "\n", block[0]), answer
    )


def parse_answer(text: str, finish_reason: str = "unknown") -> RawAnswer:
    """Parse model text as JSON, allowing a Markdown fence or surrounding prose.

    Decoding starts at the opening brace and stops where that object ends, so ``` fences inside
    the answer (a Mermaid block) and text after the object do not matter.
    """
    starts = [text.find("{")]
    fenced = _FENCED_OBJECT.search(text)
    if fenced:  # in case the prose before the fence has braces of its own
        starts.append(fenced.end())
    problem = "no JSON object"
    for start in dict.fromkeys(s for s in starts if s >= 0):
        try:
            data, _end = _DECODER.raw_decode(text, start)
        except json.JSONDecodeError as exc:
            problem = f"{exc.msg} (char {exc.pos})"  # a fixed phrase, never the reply itself
            continue
        except RecursionError:
            problem = "JSON nested too deeply"
            continue
        problem = "no answer text in the JSON"
        answer = data.get("answer")
        general = data.get("general_context")
        general = general.strip() if isinstance(general, str) else ""
        answer = answer.strip() if isinstance(answer, str) else ""
        # General context alone is usable: the caller supplies the repository answer then.
        if not answer and not general:
            continue
        citations = data.get("citations")
        gaps = data.get("gaps_and_uncertainty")
        if isinstance(gaps, str):
            gaps = [gaps]
        known = {"answer", "citations", "gaps_and_uncertainty", "general_context"}
        return RawAnswer(
            extra={k: v for k, v in data.items() if k not in known},
            answer=_restore_diagram_newlines(answer),
            general_context=general,
            citations=citations if isinstance(citations, list) else [],
            gaps_and_uncertainty=[
                g.strip() for g in gaps or [] if isinstance(g, str) and g.strip()
            ]
            if isinstance(gaps, list)
            else [],
        )
    raise _unusable(
        problem, finish_reason, len(text), "Gemini did not return a usable JSON answer."
    )


class GeminiAnswerProvider(AnswerProvider):
    """The key travels only in the ``x-goog-api-key`` header and is never logged."""

    def __init__(
        self,
        api_key: str,
        model: str,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 90.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model.strip().removeprefix("models/")
        self._transport = transport
        self._timeout = timeout_seconds
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"GeminiAnswerProvider(model={self._model!r})"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key) and bool(_MODEL_NAME.fullmatch(self._model))

    def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, object] | None = None,
    ) -> RawAnswer:
        # Checked here, not in __init__, so repository and index errors are reported first.
        if not self._api_key:
            raise _error("GEMINI_API_KEY is not set.", code="ANSWER_NOT_CONFIGURED")
        if not _MODEL_NAME.fullmatch(self._model):
            raise _error("GEMINI_MODEL is not a valid model name.", code="ANSWER_NOT_CONFIGURED")
        # maxOutputTokens is left unset on purpose: the model's own maximum applies.
        config: dict[str, object] = {"temperature": 0.1, "responseMimeType": "application/json"}
        if response_schema is not None:
            config["responseSchema"] = response_schema
        response = self._post(
            {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": config,
            }
        )
        finish_reason = "unknown"
        try:
            body = response.json()
            candidate = body["candidates"][0]
            finish_reason = gemini_code(candidate.get("finishReason"))
            parts = candidate["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            version = body.get("modelVersion")
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            # Includes safety blocks, which come back without any content.
            raise _unusable(
                "no content", finish_reason, 0, "Gemini returned no answer content."
            ) from None
        answer = parse_answer(text, finish_reason)
        answer.model_version = version if isinstance(version, str) else None
        return answer

    def _post(self, payload: dict[str, object]) -> httpx.Response:
        url = f"{GEMINI_BASE_URL}/models/{self._model}:generateContent"
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            for attempt in range(1, _MAX_ATTEMPTS + 1):
                try:
                    response = client.post(
                        url, headers={"x-goog-api-key": self._api_key}, json=payload
                    )
                except Exception as exc:  # noqa: BLE001
                    # Exception text can echo header values, so only the type is reported.
                    logger.warning("Gemini request failed: %s", exc.__class__.__name__)
                    raise _error(
                        f"Could not reach the Gemini API ({exc.__class__.__name__})."
                    ) from None
                transient = response.status_code == 429 or response.status_code >= 500
                if not transient or attempt == _MAX_ATTEMPTS:
                    break
                self._sleep(2.0**attempt)
        if response.status_code != 200:
            # Only Google's status/reason codes are forwarded, never the body itself.
            detail = gemini_error_detail(response)
            logger.warning("Gemini API returned HTTP %s%s", response.status_code, detail)
            raise _error(f"Gemini API returned HTTP {response.status_code}{detail}.")
        return response
