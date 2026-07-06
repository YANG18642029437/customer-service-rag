from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
PHONE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ORDER_ID_PATTERN = re.compile(
    r"(?:订单号\s*)?\b(?:ORDER[-_]?\d{8,}[-_]?\d*|CS\d{8,})\b",
    re.IGNORECASE,
)


def redact_text(text: str) -> str:
    """Mask common customer identifiers before external export."""

    redacted = EMAIL_PATTERN.sub("[email]", text)
    redacted = PHONE_PATTERN.sub("[phone]", redacted)
    return ORDER_ID_PATTERN.sub("[order_id]", redacted)


def redact_payload(payload: Any) -> Any:
    """Recursively redact strings in common JSON-like structures."""

    if isinstance(payload, str):
        return redact_text(payload)
    if isinstance(payload, Mapping):
        return {
            key: redact_payload(value)
            for key, value in payload.items()
        }
    if isinstance(payload, tuple):
        return tuple(redact_payload(value) for value in payload)
    if isinstance(payload, Sequence) and not isinstance(
        payload,
        (bytes, bytearray),
    ):
        return [redact_payload(value) for value in payload]
    return payload
