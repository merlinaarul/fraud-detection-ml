import pandas as pd
import numpy as np 
from sklearn.ensemble import IsolationForest

def train_isolation_forest(x_train, val):
    model = IsolationForest(contamination=val, random_state=42)
    model.fit(x_train)
    return model

def test_isolation_forest(model, x_test):
    y_pred = model.predict(x_test)
    return y_pred