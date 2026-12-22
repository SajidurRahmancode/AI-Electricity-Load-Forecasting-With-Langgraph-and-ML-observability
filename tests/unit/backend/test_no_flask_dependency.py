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


def test_observability_imports_without_flask(monkeypatch):
    """The observability singleton must import on a Flask-free install."""
    import builtins

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "flask" or name.startswith("flask."):
            raise ModuleNotFoundError("No module named 'flask'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    import importlib

    for module_name in (
        "ml.monitoring.drift_detection",
        "app.backend.infrastructure.observability_retrain",
    ):
        module = importlib.import_module(module_name)
        importlib.reload(module)
