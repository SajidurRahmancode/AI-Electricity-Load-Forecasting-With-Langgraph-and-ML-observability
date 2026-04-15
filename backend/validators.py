"""
validators.py — Input validation, sanitization, and injection detection.

Validates incoming prediction request bodies and enforces
consistent response shapes.  Also provides a standalone
``check_prompt_injection(text)`` helper used by route guards.

Usage:
    from backend.validators import WeatherPredictionRequest, ValidationError

    try:
        req = WeatherPredictionRequest(**request.get_json())
    except ValidationError as e:
        return jsonify({"error": "Validation failed", "details": e.errors()}), 400

    location = req.location   # already sanitized
    days     = req.days       # guaranteed 1-14

    # Standalone injection check (no Pydantic required):
    from backend.validators import check_prompt_injection
    threats = check_prompt_injection("some user text")
    if threats:
        return jsonify({"error": "Potentially malicious input detected"}), 400
"""

import re
import logging
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator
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

# ---------------------------------------------------------------------------
# Allowed values
# ---------------------------------------------------------------------------
ALLOWED_METHODS = {
    "ensemble",
    "langgraph",
    "statistical",
    "hybrid",
}

ALLOWED_SEASONS = {"auto", "Winter", "Spring", "Summer", "Autumn"}

# Location: letters, digits, spaces, comma, hyphen, dot, parentheses, slash
_LOCATION_SAFE = re.compile(r"[^a-zA-Z0-9\s,\-\.\(\)/]")


# ---------------------------------------------------------------------------
class WeatherPredictionRequest(BaseModel):
    """Validated and sanitized incoming prediction request."""

    location: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="City or location name",
    )
    days: int = Field(
        default=3,
        ge=1,
        le=14,
        description="Forecast horizon in days (1-14)",
    )
    method: Optional[str] = Field(
        default="ensemble",
        description=f"Prediction method: one of {sorted(ALLOWED_METHODS)}",
    )
    season: Optional[str] = Field(
        default="auto",
        description=f"Season override: one of {sorted(ALLOWED_SEASONS)}",
    )
    enable_multiquery: bool = Field(
        default=True,
        description="Allow multi-query RAG expansion",
    )

    @field_validator("location")
    @classmethod
    def sanitize_location(cls, v: str) -> str:
        clean = _LOCATION_SAFE.sub("", v).strip()
        if not clean:
            raise ValueError(
                "Location contains no valid characters after sanitization"
            )
        return clean

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ALLOWED_METHODS:
            raise ValueError(
                f"'{v}' is not a valid method. "
                f"Choose from: {sorted(ALLOWED_METHODS)}"
            )
        return v

    @field_validator("season")
    @classmethod
    def validate_season(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ALLOWED_SEASONS:
            raise ValueError(
                f"'{v}' is not a valid season. "
                f"Choose from: {sorted(ALLOWED_SEASONS)}"
            )
        return v
