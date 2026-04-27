"""
prompt_security.py — Thin shim around validators.check_prompt_injection.

All injection-detection patterns now live in validators.py.
This module keeps the ``security_guard`` singleton so existing imports
(``from backend.infrastructure.prompt_security import security_guard``) keep working.
"""

import re
import logging
from dataclasses import dataclass, field
from typing import List

from backend.infrastructure.validators import check_prompt_injection

logger = logging.getLogger(__name__)

# Safe location character set (single source — same regex as validators.py)
_LOCATION_SAFE_RE = re.compile(r"[^a-zA-Z0-9\s,\-\.\(\)/]")
MAX_LOCATION_LEN = 100


@dataclass
class ValidationResult:
    """Result container for input security checks."""

    is_safe: bool
    sanitized_input: str
    threats_detected: List[str] = field(default_factory=list)
    risk_level: str = "low"
    rejection_reason: str = ""


class PromptSecurityGuard:
    """Validates user-supplied text for injection threats and sanitizes input."""

    def validate_location(self, location: str) -> ValidationResult:
        """Validate and sanitize a user-supplied location string.

        Checks: type, length (≤ 100 chars), prompt-injection patterns, and
        strips non-alphanumeric characters.  Returns a ``ValidationResult``
        with ``is_safe=True`` and ``sanitized_input`` on success, or
        ``is_safe=False`` with a ``rejection_reason`` on failure.

        Args:
            location: Raw location string from the API request.
        """
        logger.debug("Validating location input: %r", location[:50] if isinstance(location, str) else type(location))
        if not isinstance(location, str):
            return ValidationResult(
                is_safe=False, sanitized_input="",
                risk_level="medium",
                rejection_reason="Location must be a string",
            )

        if len(location) > MAX_LOCATION_LEN:
            return ValidationResult(
                is_safe=False, sanitized_input="",
                threats_detected=["input_too_long"],
                risk_level="medium",
                rejection_reason=f"Location exceeds {MAX_LOCATION_LEN} characters",
            )

        threats = check_prompt_injection(location)
        if threats:
            logger.warning("Blocked location injection: %s", threats)
            return ValidationResult(
                is_safe=False, sanitized_input="",
                threats_detected=threats,
                risk_level="critical",
                rejection_reason="Potentially malicious input detected",
            )

        sanitized = _LOCATION_SAFE_RE.sub("", location).strip()
        if not sanitized:
            return ValidationResult(
                is_safe=False, sanitized_input="",
                threats_detected=["empty_after_sanitization"],
                risk_level="medium",
                rejection_reason="Invalid location: no valid characters remain",
            )

        return ValidationResult(
            is_safe=True,
            sanitized_input=sanitized[:MAX_LOCATION_LEN],
        )


security_guard = PromptSecurityGuard()
