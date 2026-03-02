import numpy as np
import pandas as pd
import torch
from ete4 import Tree
from imblearn.over_sampling.base import BaseOverSampler
from sklearn.utils import check_random_state

from phylomix.src.mixup import augment
from phylomix.src.mixup.data import PhylogenyDataset, PhylogenyTree


def phylomix(X, n_samples, clr=False, random_state=None):
    """
    Generate augmented data using PhyloMix augmentation.
    Parameters
    ----------
    X: pd.DataFrame
    n_samples: int
    tree: str
    clr: bool

    Returns
    -------

    """
    phylodata = PhylogenyDataset(
        X=X.to_numpy(),
        y=np.array([1]*X.shape[0]),
        ids=X.index.to_numpy(),
        features=np.array([c.split('|')[-1] for c in X.columns])
    )

    # Build the tree by iterating over each taxonomic level.
    phylotree = get_taxonomy(X)

    n = X.shape[0]
    prop_augmentation = (n_samples + n) / n

    augmented_data = augment(
        data=phylodata,
        phylogeny_tree=phylotree,
        num_samples=prop_augmentation,
        aug_type='phylomix',
        normalize=False,
        one_hot_encoding=False,
        clr=clr,
        seed=check_random_state(random_state)
    )
    X_gen = augmented_data.X[-n_samples:]
    if clr:
        X_gen = pd.DataFrame(torch.softmax(torch.tensor(X_gen), -1), columns=X.columns)
    else:
        X_gen = pd.DataFrame(X_gen, columns=X.columns)
    return X_gen

def get_taxonomy(X):
    taxonomy = Tree()
    for tax_string in X.columns:
        taxa = tax_string.split('|')
        current_node = taxonomy
        for tax in taxa:
            matching_children = [child for child in current_node.get_children() if child.name == tax]
            if matching_children:
                current_node = matching_children[0]
            else:
                current_node = current_node.add_child(name=tax)
    taxonomy = PhylogenyTree(taxonomy)
    return taxonomy



class PhyloMix(BaseOverSampler):
    """
    Oversampler for microbiome count/compositional data.

    Compatible with imblearn Pipeline:
        from imblearn.pipeline import Pipeline
        pipe = Pipeline([
            ("pre", some_preprocessor),
            ("over", MicrobiomeOverSampler(sampling_strategy="minority")),
            ("clf", classifier)
        ])

    Parameters
    ----------
    random_state : int or RandomState, default=None
        RNG seed.

    Notes
    -----
    - Input can be dense or sparse CSR. Output matches input type.
    - For compositional stability, zeros are handled by adding eps before normalization.
    """

    def __init__(
        self,
        sampling_strategy="minority",
        taxa_names=None,
        covariate_names=None,
        random_state=None,
        clr=False,
        augmentation_ratio=1.0,
    ):
        super().__init__(sampling_strategy=sampling_strategy)
        self.random_state = random_state
        self.clr = clr
        self.taxa_names = taxa_names
        self.covariate_names = covariate_names
        self.augmentation_ratio = augmentation_ratio

    def _fit_resample(self, X, y):
        n_counts = len(self.taxa_names)
        counts = X[:, :n_counts]
        covariates = X[:, n_counts:]

        counts = pd.DataFrame(counts, columns=self.taxa_names)
        covariates = pd.DataFrame(covariates, columns=self.covariate_names)

        # Kill the covariates as PhyloMix can not use them
        X_nocov = np.hstack((counts.to_numpy(), np.zeros(covariates.shape)))
        X_resampled = [X_nocov]
        y_resampled = [y.copy()]

        if self.sampling_strategy == 'minority':
            class_min = min(self.sampling_strategy_.keys(), key=lambda cls: np.sum(y == cls))
        for class_sample, n_samples in self.sampling_strategy_.items():
            if self.sampling_strategy == 'minority':
                if class_sample != class_min:
                    n_samples = 0
                else:
                    n_samples = int(np.sum(y == class_min) * (self.augmentation_ratio-1.0))
            if n_samples == 0:
                continue
            target_class_indices = np.flatnonzero(y == class_sample)
            X_new = phylomix(counts.iloc[target_class_indices], n_samples, clr=self.clr, random_state=self.random_state)
            # Adding placeholder covariates for the pipeline (unused in PhyloMix and prediction)
            covariates_new = np.zeros((n_samples, covariates.shape[1]))
            X_new = np.hstack([X_new.to_numpy(), covariates_new])
            y_new = np.array([class_sample] * n_samples, dtype=y.dtype)
            X_resampled.append(X_new)
            y_resampled.append(y_new)

        X_resampled = np.vstack(X_resampled)
        y_resampled = np.hstack(y_resampled)

        return X_resampled, y_resampled


    def _more_tags(self):
        return {
            "X_types": ["2darray"],
            "requires_y": True,
        }
