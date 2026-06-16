
import numpy as np

def detect_regime(df):
    vol = df["demand"].rolling(20).std().fillna(0)
    regime = (vol > vol.mean()).astype(int)
    return regime
