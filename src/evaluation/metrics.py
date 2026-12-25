import pandas as pd
import numpy as np 
from sklearn.metrics import precision_score, recall_score, f1_score

def evaluate_model(y_test, y_prediction):
    precision = precision_score(y_test, y_prediction)
    recall = recall_score(y_test, y_prediction)
    f1 = f1_score(y_test, y_prediction)
    return precision, recall, f1