"""Train and compare churn models built from scratch."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from models import (FEATURES, DecisionTree, Ensemble, LogisticRegression,  # noqa: E402
                    RandomForest, classification_metrics, cross_validate,
                    generate_dataset, permutation_importance, stratified_split)


def main() -> None:
    data = generate_dataset()
    print(f"Dataset: {len(data)} customers, churn rate {data['churn'].mean():.1%}")
    train, test = stratified_split(data)
    X_train = train[FEATURES].to_numpy(float)
    y_train = train["churn"].to_numpy()
    X_test = test[FEATURES].to_numpy(float)
    y_test = test["churn"].to_numpy()

    models = {
        "logistic_regression": LogisticRegression(),
        "decision_tree": DecisionTree(),
        "random_forest": RandomForest(),
        "ensemble": Ensemble(),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = classification_metrics(y_test, model.predict_proba(X_test))
        results[name] = metrics
        print(f"\n{name}: {json.dumps(metrics)}")

    print("\nLogistic regression 5-fold CV:", json.dumps(cross_validate(data)))
    importance = permutation_importance(models["ensemble"], X_test, y_test)
    print("\nPermutation feature importance (ensemble):")
    for feature, value in importance.items():
        print(f"  {feature:<24} {value:+.3f}")

    output = {"models": results, "feature_importance": importance}
    Path(__file__).parent.joinpath("results.json").write_text(
        json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
