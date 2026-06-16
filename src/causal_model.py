
import numpy as np

class CausalRiskModel:
    def fit(self, X, y, regime):
        self.global_mean = y.mean()
        self.regime_weight = regime.mean() + 0.1
        return self

    def predict_proba(self, X, regime):
        base = X.mean(axis=1)
        return 1/(1+np.exp(-(base + self.regime_weight*regime)))
