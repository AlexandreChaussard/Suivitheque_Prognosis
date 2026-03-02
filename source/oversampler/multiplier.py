import numpy as np
from sklearn.base import BaseEstimator, clone
from imblearn.base import BaseSampler
from imblearn.under_sampling import RandomUnderSampler

class MultiplierOversampler(BaseSampler, BaseEstimator):
    """
    Multiply the size of the smallest class, then make all classes exactly that size via a combination of under- and over-sampling:
      - if count > T: RandomUnderSampler down to T
      - if count < T: use provided oversampler (PhyloMix or TaxaPLN) up to T
    """
    _sampling_type = "over-sampling"  # ImbLearn API tag
    _parameter_constraints = {
        "oversampler": [BaseSampler],
        "undersampler": [None, BaseSampler],
        "sampling_strategy": [object],
    }

    def __init__(self, oversampler, undersampler=None, multiplier=2.0, sampling_strategy="auto"):
        self.oversampler = oversampler
        self.undersampler = undersampler
        self.sampling_strategy = sampling_strategy
        self.multiplier = multiplier

    def _fit_resample(self, X, y):
        y_arr = np.asarray(y)
        classes, counts = np.unique(y_arr, return_counts=True)
        min_count = counts.min()
        T = int(self.multiplier * min_count)

        Xw, yw = X, y

        # Oversample every class at the global minimum to T
        minority_classes = [c for c, cnt in zip(classes, counts) if cnt == min_count and cnt < T]
        if minority_classes:
            strat_A = {c: T for c in minority_classes}
            over_A = clone(self.oversampler).set_params(sampling_strategy=strat_A)
            Xw, yw = over_A.fit_resample(Xw, yw)

        # Downsample or upsample every other class to T
        y2 = np.asarray(yw)
        cls2, cnt2 = np.unique(y2, return_counts=True)
        to_under = {c: T for c, n in zip(cls2, cnt2) if n > T}
        to_over  = {c: T for c, n in zip(cls2, cnt2) if n < T}

        if to_under:
            rus = (clone(self.undersampler).set_params(sampling_strategy=to_under)
                   if self.undersampler is not None
                   else RandomUnderSampler(sampling_strategy=to_under))
            Xw, yw = rus.fit_resample(Xw, yw)

        if to_over:
            over_B = clone(self.oversampler).set_params(sampling_strategy=to_over)
            Xw, yw = over_B.fit_resample(Xw, yw)

        self.target_size_ = T
        self.classes_ = np.unique(yw)

        return Xw, yw
