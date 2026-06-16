
import numpy as np
import pandas as pd

def generate_data(n=2000, seed=42):
    np.random.seed(seed)
    t = np.arange(n)

    regime = np.random.choice([0,1,2], size=n, p=[0.6,0.3,0.1])

    demand = np.sin(t/50) + np.random.normal(0,0.5,n)
    supply = np.cos(t/60) + np.random.normal(0,0.5,n)

    procurement = np.random.beta(2,5,size=n)

    base_risk = 0.2 + 0.3*procurement + 0.2*np.abs(demand) + 0.2*np.abs(supply)

    shock = regime * np.random.uniform(0.2,0.8,size=n)

    prob = base_risk + shock
    prob = 1/(1+np.exp(-prob))

    y = (prob > np.random.rand(n)).astype(int)

    df = pd.DataFrame({
        "t":t,
        "demand":demand,
        "supply":supply,
        "procurement":procurement,
        "regime":regime,
        "y":y
    })

    return df
