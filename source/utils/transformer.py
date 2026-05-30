import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class InplaceTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, col, transformer):
        self.col = col
        self.transformer = transformer

    def fit(self, X, y=None):
        self.transformer.fit(X[:, self.col].reshape(-1,1), y)
        return self

    def transform(self, X):
        X_transformed = X.copy()
        X_transformed[:, self.col] = self.transformer.transform(X[:, self.col].reshape(-1,1)).reshape(-1)
        return X_transformed

class InplaceConstant(BaseEstimator, TransformerMixin):
    """
    Set a single column to a constant value (e.g., zero it out) in-place.
    """
    def __init__(self, col, value=0.0):
        self.col = int(col)
        self.value = float(value)

    def fit(self, X, y=None):
        # nothing to learn
        return self

    def transform(self, X):
        X[:, self.col] = self.value
        return X


class TaxonomicAggregation(BaseEstimator, TransformerMixin):
    """
    Sum taxonomic features up to a chosen level (p/c/o/f/g/s), collapsing to
    unique aggregated taxa. Columns beyond the provided taxa_names are passed through.
    """
    _LEVELS = ['p', 'c', 'o', 'f', 'g', 's', 't']  # we roll up from deeper (incl. t__) to any of these

    def __init__(self, taxa_names, covariate_names, aggregation_level, filter_features = None):
        """
        Parameters
        ----------
        taxa_names : list[str]
            Full hierarchical names like "p__...|c__...|...|s__...|t__...".
        aggregation_level : {'p','c','o','f','g','s'}
            Target level to aggregate to.
        """
        self.taxa_names = taxa_names
        self.covariate_names = covariate_names
        self.filter_features = filter_features
        self.aggregation_level = aggregation_level
        if aggregation_level not in self._LEVELS:
            raise ValueError(f"Invalid aggregation level '{aggregation_level}'. "
                             f"Must be one of {self._LEVELS}.")

        # Precompute the aggregation key (prefix up to requested level) for each taxon
        level_idx = {lvl: i for i, lvl in enumerate(self._LEVELS)}[aggregation_level]
        keys = []
        for name in self.taxa_names:
            parts = name.split('|')
            # find indexes of p...s among parts assuming the incoming format: p|c|o|f|g|s|t
            if len(parts) <= level_idx:
                keys.append('|'.join(parts))
            else:
                keys.append('|'.join(parts[:level_idx+1]))

        # Collapse to unique aggregated names (stable order of first appearance)
        self.n_counts_ = len(self.taxa_names)
        self._n_covariates_ = len(self.covariate_names)
        self._keys = keys
        self.aggregated_names_ = [k for k in dict.fromkeys(k for k in keys if k is not None)]
        if self.filter_features is not None:
            self.mask = np.where(np.array([1 if f in self.filter_features else 0 for f in self.aggregated_names_ + self.covariate_names]))[0]
        else:
            self.mask = np.arange(len(self.aggregated_names_) + self._n_covariates_)
        self._group_index = np.full(self.n_counts_, -1, dtype=int)
        name_to_row = {name: i for i, name in enumerate(self.aggregated_names_)}
        for j, k in enumerate(keys):
            if k is not None:
                self._group_index[j] = name_to_row[k]

        # Build a (counts -> aggregated) projector
        # Shape: (n_counts, n_agg), M[j, r]=1 if original col j belongs to aggregated row r
        n_agg = len(self.aggregated_names_)
        M = np.zeros((self.n_counts_, n_agg), dtype=np.float32)
        valid = self._group_index >= 0
        M[np.arange(self.n_counts_)[valid], self._group_index[valid]] = 1.0
        self._proj = M  # used as X_counts @ _proj

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asanyarray(X)
        X_counts = X[:, :self.n_counts_]
        X_cov = X[:, self.n_counts_:] if X.shape[1] > self.n_counts_ else None

        X_agg = X_counts @ self._proj  # (n_samples, n_agg)

        if X_cov is not None and X_cov.size:
            return np.hstack([X_agg, X_cov])[:, self.mask]
        return X_agg[:, self.mask]

    def get_feature_names_out(self, input_features=None):
        out = list(self.aggregated_names_[self.mask])
        if hasattr(self, "_n_covariates_") and self._n_covariates_ > 0:
            out += self.covariate_names
        return np.array(out, dtype=object)
