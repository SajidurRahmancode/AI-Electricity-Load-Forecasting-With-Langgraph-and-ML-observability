from __future__ import annotations

from typing import Any, List, Sequence, Tuple


class Pipeline:
    """Very small subset of sklearn.pipeline.Pipeline.

    Supports:
    - steps list of (name, transformer)
    - .fit(X, y)
    - .predict(X)
    - .named_steps dict
    """

    def __init__(self, steps: Sequence[Tuple[str, Any]]):
        self.steps: List[Tuple[str, Any]] = list(steps)
        self.named_steps = {name: transformer for name, transformer in self.steps}

    def fit(self, X, y=None):
        Xt = X
        last_index = len(self.steps) - 1
        for i, (name, transformer) in enumerate(self.steps):
            if i == last_index:
                # Final estimator
                if hasattr(transformer, "fit"):
                    transformer.fit(Xt, y)
                self.named_steps[name] = transformer
            else:
                if hasattr(transformer, "fit_transform"):
                    Xt = transformer.fit_transform(Xt, y)
                elif hasattr(transformer, "fit") and hasattr(transformer, "transform"):
                    transformer.fit(Xt, y)
                    Xt = transformer.transform(Xt)
                else:
                    # Passthrough
                    Xt = Xt
                self.named_steps[name] = transformer
        return self

    def predict(self, X):
        Xt = X
        last_index = len(self.steps) - 1
        for i, (name, transformer) in enumerate(self.steps):
            if i == last_index:
                if not hasattr(transformer, "predict"):
                    raise AttributeError("Final pipeline step does not implement predict")
                return transformer.predict(Xt)
            else:
                if hasattr(transformer, "transform"):
                    Xt = transformer.transform(Xt)
        return Xt
