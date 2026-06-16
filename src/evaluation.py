
from sklearn.metrics import roc_auc_score, f1_score

def evaluate(y_true, y_prob):
    pred = (y_prob>0.5).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "f1": f1_score(y_true, y_prob>0.5)
    }
