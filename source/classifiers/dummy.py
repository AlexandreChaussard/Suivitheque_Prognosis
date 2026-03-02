import numpy as np
from sklearn.dummy import DummyClassifier

class UniformClassifier(DummyClassifier):
    """
    A dummy classifier that generates predictions uniformly at random from the set of classes.
    """
    def __init__(self, random_state=None):
        super().__init__(strategy="uniform", random_state=random_state)
        self.random_state = random_state

    def fit(self, X, y):
        super().fit(X, y)
        self.classes_ = np.unique(y)
        self.probs = np.array([1 / len(self.classes_)] * len(self.classes_))

    def predict_proba(self, X):
        return np.tile(self.probs, (X.shape[0], 1))

    def predict(self, X):
        return np.random.choice(self.classes_, p=self.probs, size=X.shape[0])

class StratifiedClassifier(DummyClassifier):
    """
    A dummy classifier that generates predictions by respecting the training set's class distribution.
    """
    def __init__(self, random_state=None):
        super().__init__(strategy="stratified", random_state=random_state)
        self.random_state = random_state
        self.probs = None
        self.classes_ = None

    def fit(self, X, y):
        super().fit(X, y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.probs = counts / len(y)

    def predict_proba(self, X):
        return np.tile(self.probs, (X.shape[0], 1))

    def predict(self, X):
        return np.random.choice(self.classes_, p=self.probs, size=(X.shape[0],))