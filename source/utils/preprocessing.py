import numpy as np
from sklearn.base import BaseEstimator
from sklearn.preprocessing import LabelEncoder, label_binarize

from pyPLNmodels import Pln

def precode_data(counts, label, covariates=None):
    """
    Encode labels as integers and binarize for multi-class metrics

    Returns
    --------
        X: np.ndarray of shape (n_samples, n_features)
        y: np.ndarray of shape (n_samples,)
        y_bin: np.ndarray of shape (n_samples, n_classes) or (n_samples,) if binary
        sample_ids: list of str identifiers for samples
        classes: list of class names
        n_classes: int number of unique classes
    """

    sample_ids = [str(i) for i in getattr(counts, 'index', range(len(counts)))]
    X = counts.values.astype(float)
    if covariates is not None:
        covariates = covariates.loc[sample_ids]
        cov = covariates.values.astype(float)
    else:
        cov = None
    y_raw = np.asarray(label)

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    classes = list(le.classes_)
    n_classes = len(classes)
    print('Detected classes:', le.classes_)
    print('Encoded as:', le.transform(le.classes_))

    y_bin = label_binarize(y, classes=range(n_classes)) if n_classes > 2 else y
    return X, y, cov, y_bin, sample_ids, classes, n_classes, le


class CompositionalTransformer(BaseEstimator):
    """
    Assumes input is a 2D numpy array or pandas DataFrame of counts.
    """

    def __init__(self, method: str = "clr", pseudocount: float = 0.5, n_counts = None):
        assert method in {"none", "relative", "clr", "pln", "softmax"}
        self.method = method
        self.pseudocount = pseudocount
        self.n_counts = n_counts

    def fit(self, X, y=None):
        return self

    def _transform_counts(self, X):
        X = np.asarray(X, dtype=float)
        if self.method == "none":
            return X
        # Row sums
        rs = X.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        if self.method == "relative":
            return X / rs
        if self.method == "softmax":
            expX = np.exp(X)
            rss = expX.sum(axis=1, keepdims=True)
            rss[rss == 0] = 1.0
            return expX / rss
        if self.method == "pln":
            pln_model_ = Pln(X + 1e-12, add_const=True)  # avoid zeros filtered by the package
            pln_model_.fit(tol=1e-5, nb_max_iteration=30_000)
            return pln_model_.latent_mean.numpy()
        # CLR
        Xp = X + float(self.pseudocount)
        logX = np.log(Xp)
        gm = logX.mean(axis=1, keepdims=True)
        clrX = logX - gm
        return clrX

    def transform(self, X):
        if self.n_counts is not None:
            counts = X[:, :self.n_counts]
            covariates = X[:, self.n_counts:]
            transformed_counts = self._transform_counts(counts)
            return np.hstack([transformed_counts, covariates])
        return self._transform_counts(X)