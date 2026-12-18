"""Customer churn prediction with ML models built from scratch.

Models implemented manually in NumPy / pure Python:
- Logistic regression (gradient descent + L2 regularisation)
- Decision tree (Gini impurity, quantile threshold search)
- Random forest (bootstrap aggregation + feature subsampling)
- Soft-voting ensemble of the above

Evaluation: stratified split, 5-fold cross-validation, accuracy,
precision, recall, F1, ROC-AUC, confusion matrix, permutation
feature importance. No scikit-learn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "tenure_months", "monthly_charges", "support_calls", "usage_gb",
    "payment_delay_days", "contract_monthly", "contract_yearly",
    "has_streaming", "has_security", "satisfaction_score",
]


def generate_dataset(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    monthly = rng.normal(65, 25, n).clip(15, 140)
    support = rng.poisson(1.6, n).clip(0, 10)
    usage = rng.normal(120, 70, n).clip(0, 400)
    delay = rng.poisson(3, n).clip(0, 30)
    contract = rng.choice(["monthly", "yearly", "two_year"], n, p=[0.55, 0.3, 0.15])
    streaming = rng.integers(0, 2, n)
    security = rng.integers(0, 2, n)
    satisfaction = rng.normal(3.6, 1.0, n).clip(1, 5)

    logit = (
        0.7
        - 0.055 * tenure
        + 0.018 * monthly
        + 0.45 * support
        - 0.004 * usage
        + 0.07 * delay
        + 1.15 * (contract == "monthly")
        + 0.35 * (contract == "yearly")
        - 0.35 * streaming
        - 0.30 * security
        - 0.95 * satisfaction
        + rng.normal(0, 0.4, n)
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < probability).astype(int)

    return pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly.round(2),
        "support_calls": support,
        "usage_gb": usage.round(1),
        "payment_delay_days": delay,
        "contract_monthly": (contract == "monthly").astype(int),
        "contract_yearly": (contract == "yearly").astype(int),
        "has_streaming": streaming,
        "has_security": security,
        "satisfaction_score": satisfaction.round(2),
        "churn": churn,
    })


def stratified_split(data: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    test_index = []
    for label in data["churn"].unique():
        index = data.index[data["churn"] == label].to_numpy()
        rng.shuffle(index)
        test_index.extend(index[: int(len(index) * test_ratio)])
    test = data.loc[sorted(test_index)].reset_index(drop=True)
    train = data.drop(index=test_index).reset_index(drop=True)
    return train, test


class LogisticRegression:
    def __init__(self, lr: float = 0.1, epochs: int = 800, l2: float = 0.01):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0) + 1e-9
        X_scaled = (X - self.mean_) / self.std_
        self.weights_ = np.zeros(X.shape[1])
        self.bias_ = 0.0
        # Balanced class weights: churners are the minority class, and
        # missing them (false negatives) is the expensive error.
        positives = max(y.sum(), 1)
        negatives = max(len(y) - positives, 1)
        sample_weight = np.where(y == 1, len(y) / (2 * positives),
                                 len(y) / (2 * negatives))
        for _ in range(self.epochs):
            probs = self._sigmoid(X_scaled @ self.weights_ + self.bias_)
            error = (probs - y) * sample_weight
            grad_w = X_scaled.T @ error / len(y) + self.l2 * self.weights_
            self.weights_ -= self.lr * grad_w
            self.bias_ -= self.lr * error.mean()
        return self

    @staticmethod
    def _sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(((X - self.mean_) / self.std_) @ self.weights_ + self.bias_)


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "probability")

    def __init__(self, probability: float):
        self.feature = self.threshold = self.left = self.right = None
        self.probability = probability


class DecisionTree:
    def __init__(self, max_depth: int = 6, min_samples: int = 20,
                 max_features: int | None = None, seed: int = 42):
        self.max_depth, self.min_samples = max_depth, min_samples
        self.max_features, self.seed = max_features, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        self.rng_ = np.random.default_rng(self.seed)
        self.root_ = self._build(X, y, depth=0)
        return self

    @staticmethod
    def _gini(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        p = y.mean()
        return 2 * p * (1 - p)

    def _build(self, X, y, depth) -> _Node:
        node = _Node(float(y.mean()))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples \
                or len(np.unique(y)) == 1:
            return node
        n_features = X.shape[1]
        features = range(n_features)
        if self.max_features and self.max_features < n_features:
            features = self.rng_.choice(n_features, self.max_features, replace=False)
        best_gain, best = 0.0, None
        parent_gini = self._gini(y)
        for feature in features:
            thresholds = np.quantile(X[:, feature], [0.2, 0.35, 0.5, 0.65, 0.8])
            for threshold in np.unique(thresholds):
                left = X[:, feature] <= threshold
                if left.sum() < self.min_samples or (~left).sum() < self.min_samples:
                    continue
                weighted = (left.mean() * self._gini(y[left])
                            + (~left).mean() * self._gini(y[~left]))
                gain = parent_gini - weighted
                if gain > best_gain:
                    best_gain, best = gain, (feature, threshold, left)
        if best is None:
            return node
        feature, threshold, left = best
        node.feature, node.threshold = int(feature), float(threshold)
        node.left = self._build(X[left], y[left], depth + 1)
        node.right = self._build(X[~left], y[~left], depth + 1)
        return node

    def _predict_one(self, node: _Node, row: np.ndarray) -> float:
        while node.feature is not None:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.probability

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(self.root_, row) for row in X])


class RandomForest:
    def __init__(self, n_trees: int = 40, max_depth: int = 7, seed: int = 42):
        self.n_trees, self.max_depth, self.seed = n_trees, max_depth, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        max_features = max(2, int(np.sqrt(X.shape[1])) + 1)
        positive_idx = np.where(y == 1)[0]
        negative_idx = np.where(y == 0)[0]
        for i in range(self.n_trees):
            # Balanced bootstrap: equal churners and non-churners per tree
            sample = np.concatenate([
                rng.choice(positive_idx, len(positive_idx), replace=True),
                rng.choice(negative_idx, len(positive_idx), replace=True),
            ])
            tree = DecisionTree(max_depth=self.max_depth,
                                max_features=max_features, seed=self.seed + i)
            self.trees_.append(tree.fit(X[sample], y[sample]))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)


class Ensemble:
    """Soft-voting ensemble: logistic regression + random forest."""

    def __init__(self):
        self.logistic = LogisticRegression()
        self.forest = RandomForest()

    def fit(self, X, y):
        self.logistic.fit(X, y)
        self.forest.fit(X, y)
        return self

    def predict_proba(self, X):
        return 0.4 * self.logistic.predict_proba(X) + 0.6 * self.forest.predict_proba(X)


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    positives, negatives = y_true.sum(), len(y_true) - y_true.sum()
    return float((ranks[y_true == 1].sum() - positives * (positives + 1) / 2)
                 / (positives * negatives))


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray,
                           threshold: float = 0.5) -> dict:
    predicted = (probabilities >= threshold).astype(int)
    tp = int(((predicted == 1) & (y_true == 1)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": round((tp + tn) / len(y_true), 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "roc_auc": round(roc_auc(y_true, probabilities), 3),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def cross_validate(data: pd.DataFrame, folds: int = 5, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    index = np.arange(len(data))
    rng.shuffle(index)
    fold_size = len(data) // folds
    aucs = []
    for fold in range(folds):
        test_idx = index[fold * fold_size:(fold + 1) * fold_size]
        train_idx = np.setdiff1d(index, test_idx)
        model = LogisticRegression(epochs=400).fit(
            data[FEATURES].to_numpy(float)[train_idx],
            data["churn"].to_numpy()[train_idx])
        probs = model.predict_proba(data[FEATURES].to_numpy(float)[test_idx])
        aucs.append(roc_auc(data["churn"].to_numpy()[test_idx], probs))
    return {"folds": folds, "mean_roc_auc": round(float(np.mean(aucs)), 3),
            "std_roc_auc": round(float(np.std(aucs)), 3)}


def permutation_importance(model, X: np.ndarray, y: np.ndarray,
                           seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    baseline = roc_auc(y, model.predict_proba(X))
    importance = {}
    for i, feature in enumerate(FEATURES):
        shuffled = X.copy()
        shuffled[:, i] = rng.permutation(shuffled[:, i])
        importance[feature] = round(baseline - roc_auc(y, model.predict_proba(shuffled)), 3)
    return dict(sorted(importance.items(), key=lambda kv: -kv[1]))


def tune_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Pick the decision threshold that maximises F1 (on validation data)."""
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.1, 0.91, 0.05):
        f1 = classification_metrics(y_true, probabilities, float(threshold))["f1"]
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), f1
    return round(best_threshold, 2)
