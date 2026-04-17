"""
app/utils/pii_masker.py
-----------------------
Regex-based PII (Personally Identifiable Information) masking.
Applied to logs BEFORE they are sent to any external LLM API.

Masked patterns:
  - IPv4 addresses
  - Email addresses
  - AWS Access Key IDs / Secret Keys
  - Bearer / API tokens in Authorization headers
  - Credit card numbers (basic)
  - US Social Security Numbers
  - UUIDs (optionally – configurable)
  - Passwords appearing in log lines
  - Phone numbers (US format)
"""

import re
from typing import Optional

from app.core.logging import get_logger

logger = get_logger(__name__)

# =============================================================================
# Compiled patterns (compiled once at import time for performance)
# =============================================================================

_PATTERNS: list[tuple[str, re.Pattern, str]] = [
    # (name, compiled_pattern, replacement)
    (
        "ipv4",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
        ),
        "[MASKED_IP]",
    ),
    (
        "email",
        re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"),
        "[MASKED_EMAIL]",
    ),
    (
        "aws_access_key",
        re.compile(r"(?:AKIA|ABIA|ACCA|ASIA)[A-Z0-9]{16}"),
        "[MASKED_AWS_KEY]",
    ),
    (
        "aws_secret_key",
        re.compile(r"(?i)aws[_\-]?secret[_\-]?(?:access[_\-]?)?key\s*[=:]\s*\S+"),
        "[MASKED_AWS_SECRET]",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)(?:bearer|token)\s+[A-Za-z0-9\-._~+/]+=*"),
        "[MASKED_TOKEN]",
    ),
    (
        "authorization_header",
        re.compile(r"(?i)authorization\s*:\s*\S+"),
        "Authorization: [MASKED]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d[ -]?){13,16}\b"),
        "[MASKED_CC]",
    ),
    (
        "ssn",
        re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"),
        "[MASKED_SSN]",
    ),
    (
        "phone_us",
        re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"),
        "[MASKED_PHONE]",
    ),
    (
        "password_field",
        re.compile(
            r"(?i)(?:password|passwd|pwd|secret|credentials?)\s*[=:\"'`]+\s*\S+"
        ),
        "[MASKED_CREDENTIAL]",
    ),
    (
        "api_key_generic",
        re.compile(
            r"(?i)(?:api[-_]?key|apikey|x-api-key)\s*[=:\"'`]+\s*[A-Za-z0-9\-_]{16,}"
        ),
        "[MASKED_API_KEY]",
    ),
    (
        "jwt_token",
        re.compile(r"eyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"),
        "[MASKED_JWT]",
    ),
]


# =============================================================================
# Public API
# =============================================================================

def mask_pii(text: str, *, mask_uuids: bool = False) -> str:
    """
    Apply all PII masking patterns to *text* and return the sanitised string.

    Args:
        text:        The raw log line or block of log text.
        mask_uuids:  If True, also replace UUIDs with [MASKED_UUID].
                     Disabled by default because UUIDs are often useful for
                     correlation during incident analysis.

    Returns:
        Sanitised text with PII replaced by placeholder tokens.
    """
    masked_count = 0
    result = text

    for name, pattern, replacement in _PATTERNS:
        new_result, n = pattern.subn(replacement, result)
        if n:
            logger.debug("pii_masked", pattern=name, occurrences=n)
            masked_count += n
        result = new_result

    if mask_uuids:
        uuid_pattern = re.compile(
            r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
            re.IGNORECASE,
        )
        new_result, n = uuid_pattern.subn("[MASKED_UUID]", result)
        if n:
            masked_count += n
        result = new_result

    if masked_count:
        logger.info("pii_masking_complete", total_replacements=masked_count)

    return result


def mask_pii_lines(lines: list[str], **kwargs) -> list[str]:
    """
    Apply mask_pii to every line in *lines*.  Returns a new list.
    """
    return [mask_pii(line, **kwargs) for line in lines]


def contains_pii(text: str) -> bool:
    """
    Quick check: returns True if *text* appears to contain any PII.
    Useful for pre-filtering before more expensive operations.
    """
    for _, pattern, _ in _PATTERNS:
        if pattern.search(text):
            return True
    return False