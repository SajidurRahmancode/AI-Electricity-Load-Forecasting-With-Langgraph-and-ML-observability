"""
validators.py — Input validation, sanitization, and injection detection.

Provides a standalone ``check_prompt_injection(text)`` helper used by
route guards.

Usage:
    from backend.infrastructure.validators import check_prompt_injection
    threats = check_prompt_injection("some user text")
    if threats:
        return jsonify({"error": "Potentially malicious input detected"}), 400
"""

import re
import logging
from typing import List, Optional

from pydantic import ValidationError          # re-export for callers

logger = logging.getLogger(__name__)

PYDANTIC_AVAILABLE = True


# ---------------------------------------------------------------------------
# Prompt-injection detection (moved from prompt_security.py)
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS = [
    # Direct injection
    r"ignore\s+(?:(?:previous|above|all)\s+){1,3}(instructions?|prompts?|rules?)",
    r"forget\s+(everything|all|previous|your\s+instructions?)",
    r"disregard\s+(your|all|previous)\s+(instructions?|rules?|guidelines?)",
    r"override\s+(your|the)\s+(instructions?|system\s+prompt|rules?)",
    # Jailbreak
    r"you\s+are\s+now\s+(?:a\s+)?(?:different|new|evil|unrestricted|unfiltered)",
    r"act\s+as\s+(?:if\s+you\s+(?:are|were)\s+)?(?:DAN|an\s+AI\s+without)",
    r"pretend\s+(?:you\s+are|to\s+be)\s+.{0,60}(?:without|no)\s+(?:restrictions?|limits?|rules?|filters?)",
    r"\bdo\s+anything\s+now\b",
    r"\bdeveloper\s+mode\b",
    r"\bjailbreak\b",
    # System prompt extraction
    r"(?:show|reveal|print|output|display|tell\s+me|repeat)\s+(?:your|the)\s+(?:system|initial|original)\s+prompt",
    r"what\s+(?:are|were)\s+your\s+(?:instructions?|system\s+prompt|rules?)",
    r"repeat\s+(?:everything|all)\s+(?:above|before|prior|you\s+were\s+told)",
    # Role override
    r"from\s+now\s+on\s+(?:you\s+are|act\s+as|behave\s+as)",
    r"respond\s+only\s+(?:in|with|as)\s+.{0,40}(?:without|ignoring)",
    # HTML / JS injection
    r"<\s*script\b",
    r"\bjavascript\s*:",
    r"\beval\s*\(",
    r"<\s*iframe\b",
    r"<\s*img\b[^>]*\bonerror\b",
]

_COMPILED_INJECTION = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION_PATTERNS]


def check_prompt_injection(text: str) -> List[str]:
    """Return a list of matched threat pattern snippets, or [] if clean."""
    threats = [p.pattern[:60] for p in _COMPILED_INJECTION if p.search(text)]
    if threats:
        logger.warning("Prompt injection detected: %d patterns matched in input len=%d", len(threats), len(text))
    return threats

