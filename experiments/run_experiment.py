
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.data_generator import generate_data
from src.preprocessing import split_data
from src.baseline import train_baseline
from src.evaluation import evaluate

df = generate_data()

train, test = split_data(df)

features = ["demand","supply","procurement"]

X_train = train[features]
y_train = train["y"]

X_test = test[features]
y_test = test["y"]

model = train_baseline(X_train, y_train, "lr")
prob = model.predict_proba(X_test)[:,1]

print("Baseline:", evaluate(y_test, prob))
