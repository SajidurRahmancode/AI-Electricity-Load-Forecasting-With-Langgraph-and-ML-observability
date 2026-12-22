"""Guards the FastAPI migration against re-introducing a Flask dependency.

Flask is not declared in requirements.txt, so any module-level `import flask`
breaks startup on a clean install even though it may work locally.
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIRS = ("app", "ml", "shared")


def _python_sources():
    for directory in SOURCE_DIRS:
        yield from (REPO_ROOT / directory).rglob("*.py")


def test_requirements_do_not_declare_flask():
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    declared = [
        line.strip()
        for line in requirements.splitlines()
        if line.strip().lower().startswith("flask")
    ]
    assert not declared, f"Flask declared in requirements.txt: {declared}"


def test_no_source_file_imports_flask():
    offenders = []
    for path in _python_sources():
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith(("import flask", "from flask")):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}")

    assert not offenders, (
        "Flask imports found in source (not in requirements.txt): "
        + ", ".join(offenders)
    )


def test_observability_imports_with_flask_absent(monkeypatch):
    """Importing the observability chain must not require Flask.

    Blocks Flask at the sys.modules level, which (unlike patching
    builtins.__import__) also applies to importlib-driven imports.
    """
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "flask", None)

    for module_name in (
        "ml.monitoring.drift_detection",
        "app.backend.infrastructure.observability_retrain",
        "app.backend.infrastructure.ml_observability",
    ):
        sys.modules.pop(module_name, None)

    try:
        for module_name in (
            "ml.monitoring.drift_detection",
            "app.backend.infrastructure.observability_retrain",
            "app.backend.infrastructure.ml_observability",
        ):
            assert importlib.import_module(module_name) is not None
    finally:
        # Leave a clean, Flask-free-import-tested state for later tests.
        monkeypatch.undo()
        for module_name in (
            "ml.monitoring.drift_detection",
            "app.backend.infrastructure.observability_retrain",
            "app.backend.infrastructure.ml_observability",
        ):
            sys.modules.pop(module_name, None)
            importlib.import_module(module_name)
