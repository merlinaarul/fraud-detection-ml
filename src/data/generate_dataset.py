import pandas as pd
import numpy as np

def generate_dataset(path) :
    df = pd.read_csv(path)
    return df