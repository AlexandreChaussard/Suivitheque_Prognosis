import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class MLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        hidden_dims=(64, 64, 32),
        dropout=0.1,
        random_state=42,
        max_epochs=100,
        batch_size=64,
        learning_rate=0.001,
        weight_decay=1e-3,
        early_stopping_patience=10,
        device=None,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.random_state = random_state
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.early_stopping_patience = early_stopping_patience
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")


    def build_model(self, X, y):

        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            random.seed(self.random_state)
            np.random.seed(self.random_state)

        self.input_dim = X.shape[1]
        self.n_classes = len(np.unique(y))
        layers = []
        input_dim = self.input_dim
        for i, hidden_dim in enumerate(self.hidden_dims):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, self.n_classes))

        self.model_ = nn.Sequential(*layers).to(self.device, dtype=torch.float32)
        return self.model_

    def fit(self, X, y):
        self.model_ = self.build_model(X, y)
        X = torch.tensor(X, dtype=torch.float32).to(self.device)
        y = torch.tensor(y, dtype=torch.long).to(self.device)

        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        best_loss = float('inf')
        patience_counter = 0

        for epoch in range(self.max_epochs):
            self.model_.train()
            optimizer.zero_grad()
            outputs = self.model_(X)
            loss = self.loss(outputs, y)
            loss.backward()
            optimizer.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.early_stopping_patience:
                break

        return self

    def predict(self, X):
        self.model_.eval()
        X = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            outputs = self.model_(X)
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
        return preds

    def predict_proba(self, X):
        self.model_.eval()
        X = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            outputs = self.model_(X)
            probabilities = F.softmax(outputs, dim=1).cpu().numpy()
        return probabilities

    def loss(self, outputs, targets):
        return F.cross_entropy(outputs, targets)

