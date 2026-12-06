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
from app.gemini_errors import gemini_error_detail
from app.qa.models import RawAnswer

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_MAX_ATTEMPTS = 3
_MODEL_NAME = re.compile(r"[A-Za-z0-9._-]+")
_FENCED = re.compile(r"```(?:json)?\s*\n(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)


class AnswerProvider(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def generate_answer(self, system_prompt: str, user_prompt: str) -> RawAnswer: ...

    @property
    def is_configured(self) -> bool:
        """Whether generate_answer can be attempted at all (e.g. an API key is set)."""
        return True


def _error(message: str, code: str = "ANSWER_FAILED") -> RepoGuideError:
    return RepoGuideError(message, code=code, status_code=503)


def parse_answer(text: str) -> RawAnswer:
    """Parse model text as JSON, allowing a Markdown fence or surrounding prose."""
    candidates = [text]
    fenced = _FENCED.search(text)
    if fenced:
        candidates.append(fenced.group(1))
    first, last = text.find("{"), text.rfind("}")
    if 0 <= first < last:
        candidates.append(text[first : last + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if not isinstance(data, dict):
            continue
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
            answer=answer,
            general_context=general,
            citations=citations if isinstance(citations, list) else [],
            gaps_and_uncertainty=[
                g.strip() for g in gaps or [] if isinstance(g, str) and g.strip()
            ]
            if isinstance(gaps, list)
            else [],
        )
    raise _error("Gemini did not return a usable JSON answer.")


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

    def generate_answer(self, system_prompt: str, user_prompt: str) -> RawAnswer:
        # Checked here, not in __init__, so repository and index errors are reported first.
        if not self._api_key:
            raise _error("GEMINI_API_KEY is not set.", code="ANSWER_NOT_CONFIGURED")
        if not _MODEL_NAME.fullmatch(self._model):
            raise _error("GEMINI_MODEL is not a valid model name.", code="ANSWER_NOT_CONFIGURED")
        response = self._post(
            {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            }
        )
        try:
            body = response.json()
            parts = body["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            version = body.get("modelVersion")
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            # Includes safety blocks, which come back without any content.
            raise _error("Gemini returned no answer content.") from None
        answer = parse_answer(text)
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
