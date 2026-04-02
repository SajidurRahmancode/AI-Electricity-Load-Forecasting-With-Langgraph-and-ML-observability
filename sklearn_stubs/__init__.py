"""Lightweight local sklearn shim.

This package exists to provide just enough of the scikit-learn API
used by this project (pipeline, compose, preprocessing, ensemble,
metrics) so tests can run even when the system scikit-learn wheels
are not importable in this environment.

It deliberately does NOT depend on the real scikit-learn package.
"""

from . import pipeline, compose, preprocessing, ensemble, metrics  # noqa: F401
