
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_baseline(X_train, y_train, model="lr"):
    if model=="lr":
        clf = LogisticRegression(max_iter=200)
    else:
        clf = RandomForestClassifier(n_estimators=50)
    clf.fit(X_train, y_train)
    return clf
