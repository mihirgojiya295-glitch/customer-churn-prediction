# Customer Churn Prediction — ML Models from Scratch

Predicts which customers will churn using **four models implemented manually** — no scikit-learn — with proper handling of class imbalance and full evaluation.

## Models built from scratch

| Model | Implementation |
|---|---|
| Logistic regression | Gradient descent, L2 regularisation, balanced class weights |
| Decision tree | Gini impurity, quantile threshold search |
| Random forest | Balanced bootstrap aggregation + feature subsampling |
| Ensemble | Soft voting (logistic regression + random forest) |

## Pipeline

- Synthetic dataset: 3,000 customers, 10 features, 14.2% churn rate
- Stratified train/test split (class ratio preserved)
- Class-imbalance handling: balanced class weights + balanced bootstrap, because missing a churner costs more than a false alarm
- 5-fold cross-validation, confusion matrix, permutation feature importance

## Results (held-out test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.752 | 0.332 | 0.741 | 0.458 | 0.821 |
| Decision tree | 0.858 | 0.500 | 0.224 | 0.309 | 0.743 |
| Random forest | 0.752 | 0.322 | 0.682 | 0.438 | 0.808 |
| **Ensemble** | **0.767** | **0.348** | **0.741** | **0.474** | **0.821** |

5-fold cross-validated ROC-AUC (logistic regression): **0.843 ± 0.014**

Top churn drivers (permutation importance): **tenure, satisfaction score, support calls, monthly charges, monthly contract** — new, unhappy customers on monthly contracts with many support calls churn most.

Note the accuracy trap: the decision tree has the highest accuracy but catches only 22% of churners. The ensemble trades raw accuracy for 74% recall, which is what a retention team actually needs.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Concepts used

Logistic regression · decision trees · random forests · ensembles · class imbalance · stratified sampling · cross-validation · ROC-AUC · precision/recall/F1 · permutation importance

## Future improvements

- Gradient boosting implementation
- Probability calibration and threshold tuning by business cost
- SHAP-style explanations

---

Built by [Mihir Gojiya](https://github.com/mihirgojiya295-glitch) — B.Tech CSE (AI), Parul University, 2026.
