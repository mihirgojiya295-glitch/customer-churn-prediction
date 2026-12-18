import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from models import (FEATURES, Ensemble, classification_metrics,  # noqa: E402
                    generate_dataset, roc_auc, stratified_split)


class TestChurnModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = generate_dataset(n=1500)
        train, test = stratified_split(data)
        cls.X_train = train[FEATURES].to_numpy(float)
        cls.y_train = train["churn"].to_numpy()
        cls.X_test = test[FEATURES].to_numpy(float)
        cls.y_test = test["churn"].to_numpy()

    def test_roc_auc_perfect_and_random(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_ensemble_beats_chance(self):
        model = Ensemble().fit(self.X_train, self.y_train)
        metrics = classification_metrics(
            self.y_test, model.predict_proba(self.X_test))
        self.assertGreater(metrics["roc_auc"], 0.75)
        self.assertGreater(metrics["accuracy"], 0.7)

    def test_probabilities_in_range(self):
        model = Ensemble().fit(self.X_train, self.y_train)
        probs = model.predict_proba(self.X_test)
        self.assertTrue(((probs >= 0) & (probs <= 1)).all())


if __name__ == "__main__":
    unittest.main()
