import numpy as np


class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


class OrdinalEncoder:
    def __init__(self, categories="auto", handle_unknown="error", unknown_value=None):
        self.categories = categories
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self._mapping = None

    def fit(self, X, y=None):
        X = np.asarray(X).reshape(-1, 1)
        if self.categories == "auto":
            cats = np.unique(X[:, 0])
        else:
            # Expect a single list of categories
            cats = list(self.categories[0])
        self._mapping = {val: idx for idx, val in enumerate(cats)}
        return self

    def transform(self, X):
        X = np.asarray(X).reshape(-1, 1)
        out = []
        for val in X[:, 0]:
            if val in self._mapping:
                out.append(self._mapping[val])
            else:
                if self.handle_unknown == "use_encoded_value" and self.unknown_value is not None:
                    out.append(self.unknown_value)
                else:
                    raise ValueError(f"Unknown category {val!r}")
        return np.asarray(out, dtype=float).reshape(-1, 1)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)
