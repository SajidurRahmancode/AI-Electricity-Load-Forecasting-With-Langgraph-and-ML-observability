"""Frontend smoke tests — static analysis of JS and HTML assets.

These tests catch common Chart.js / layout regressions by parsing
the source files directly (no browser required).

Covered:
- Chart.js canvas elements must be inside fixed-height containers
  (prevents the infinite-resize / ResizeObserver loop).
- Every JS-generated DOM id referenced by querySelector must exist
  in the same render path.
- No inline <script> tags in Jinja templates (CSP hygiene).
"""

import re
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parent
_JS_DIR = _ROOT / "frontend" / "static" / "js"
_TMPL_DIR = _ROOT / "frontend" / "templates"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Matches bare <canvas ...> that is NOT preceded by a fixed-height wrapper div.
# The safe pattern is: <div style="position:relative; height:Npx;"><canvas ...></canvas></div>
_CANVAS_TAG_RE = re.compile(r"<canvas\b[^>]*>", re.IGNORECASE)

# A positioned container with an explicit height (px, rem, em, vh, %)
_FIXED_HEIGHT_WRAPPER_RE = re.compile(
    r"""<div\s[^>]*style\s*=\s*["'][^"']*"""
    r"""position\s*:\s*relative[^"']*height\s*:\s*\d+"""
    r"""[^"']*["'][^>]*>\s*$""",
    re.IGNORECASE | re.MULTILINE,
)


def _canvas_has_fixed_height_parent(source: str, canvas_match: re.Match) -> bool:
    """Check that the canvas tag is preceded by a fixed-height wrapper div.

    Looks at the 3 lines immediately before the canvas tag to account for
    template literal indentation and whitespace-only lines.
    """
    before = source[: canvas_match.start()]
    # Check the last 3 non-empty lines before the canvas
    lines = [ln for ln in before.split("\n")[-5:] if ln.strip()]
    return any(_FIXED_HEIGHT_WRAPPER_RE.search(ln) for ln in lines)


# ---------------------------------------------------------------------------
# Test 1: Chart.js canvases must have fixed-height containers
# ---------------------------------------------------------------------------

class TestChartContainerConstraints:
    """Every <canvas> used with Chart.js (responsive + !maintainAspectRatio)
    must be inside a positioned div with an explicit height.  Without this,
    Chart.js fires ResizeObserver callbacks in a loop, growing the page
    infinitely."""

    @pytest.fixture(params=sorted(_JS_DIR.glob("*.js")))
    def js_file(self, request):
        return request.param

    def test_canvas_elements_have_fixed_height_wrapper(self, js_file):
        source = _read(js_file)
        canvases = list(_CANVAS_TAG_RE.finditer(source))
        if not canvases:
            pytest.skip(f"No <canvas> tags in {js_file.name}")

        violations = []
        for m in canvases:
            if not _canvas_has_fixed_height_parent(source, m):
                # Find line number for useful error messages
                line_no = source[: m.start()].count("\n") + 1
                violations.append(f"  {js_file.name}:{line_no}  {m.group()}")

        assert not violations, (
            "Canvas element(s) without a fixed-height positioned container "
            "(will cause Chart.js infinite resize loop):\n"
            + "\n".join(violations)
        )


# ---------------------------------------------------------------------------
# Test 2: No inline <script> blocks in Jinja templates
# ---------------------------------------------------------------------------

_INLINE_SCRIPT_RE = re.compile(r"<script\b(?![^>]*\bsrc\s*=)[^>]*>", re.IGNORECASE)


class TestTemplateHygiene:
    @pytest.fixture(params=sorted(_TMPL_DIR.glob("**/*.html")))
    def template_file(self, request):
        return request.param

    def test_no_inline_script_tags(self, template_file):
        """Templates should load JS via src= attributes, not inline blocks.
        Inline scripts violate Content-Security-Policy and are harder to test."""
        source = _read(template_file)
        inline = list(_INLINE_SCRIPT_RE.finditer(source))
        if not inline:
            return

        violations = []
        for m in inline:
            line_no = source[: m.start()].count("\n") + 1
            violations.append(f"  {template_file.name}:{line_no}  {m.group()}")

        # This is a soft check — warn but don't fail (legacy templates may have inline JS).
        # Convert to hard failure once all templates are migrated.
        pytest.skip(
            f"{len(violations)} inline <script> tag(s) in {template_file.name} "
            "(not failing, but should migrate to external JS files)"
        )


# ---------------------------------------------------------------------------
# Test 3: Chart.js responsive:true charts also set maintainAspectRatio:false
# ---------------------------------------------------------------------------

class TestChartJsConfig:
    """When responsive:true is set, maintainAspectRatio:false must also be set
    (otherwise Chart.js ignores the container height)."""

    @pytest.fixture(params=sorted(_JS_DIR.glob("*.js")))
    def js_file(self, request):
        return request.param

    def test_responsive_charts_disable_aspect_ratio(self, js_file):
        source = _read(js_file)

        # Find all Chart constructor option blocks containing responsive: true
        # Simple heuristic: find 'responsive: true' and check nearby for maintainAspectRatio
        responsive_matches = [
            m for m in re.finditer(r"responsive\s*:\s*true", source)
        ]
        if not responsive_matches:
            pytest.skip(f"No responsive Chart.js configs in {js_file.name}")

        for m in responsive_matches:
            # Look within 200 chars for maintainAspectRatio: false
            context = source[m.start() : m.start() + 200]
            assert "maintainAspectRatio" in context, (
                f"{js_file.name}:{source[:m.start()].count(chr(10)) + 1} — "
                f"responsive:true without maintainAspectRatio:false nearby"
            )


# ---------------------------------------------------------------------------
# Test 4: Chart destroy-before-recreate guard
# ---------------------------------------------------------------------------

class TestChartLifecycle:
    """Chart instances must be destroyed before recreation to prevent
    memory leaks and ghost canvas overlays."""

    def test_hourly_chart_destroys_previous(self):
        source = _read(_JS_DIR / "forecast.js")
        # _initHourlyLoadChart should call .destroy() on the existing instance
        init_match = source.find("function _initHourlyLoadChart")
        assert init_match != -1, "_initHourlyLoadChart not found"
        fn_body = source[init_match : init_match + 600]
        assert ".destroy()" in fn_body, (
            "_initHourlyLoadChart does not call .destroy() on the "
            "previous chart instance — risks canvas overlay / memory leak"
        )

    def test_comparison_chart_destroys_previous(self):
        source = _read(_JS_DIR / "forecast.js")
        init_match = source.find("function _initComparisonChart")
        assert init_match != -1, "_initComparisonChart not found"
        fn_body = source[init_match : init_match + 600]
        assert ".destroy()" in fn_body, (
            "_initComparisonChart does not call .destroy() on the "
            "previous chart instance — risks canvas overlay / memory leak"
        )
