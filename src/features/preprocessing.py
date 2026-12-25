import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def dataload(df):
    x = df.drop(columns="Class")
    y = df["Class"]
    return x, y

def normalisation(x_train):
    scaler = StandardScaler()
    scaler.fit(x_train)
    x_scaler = scaler.transform(x_train)
    return x_scaler, scaler

def train_test_data(x, y):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.25, random_state=42, stratify=y_train)
    return x_train, x_test, x_val, y_train, y_test, y_val

def load_and_preprocessing(df):
    x, y = dataload(df)
    x_train, x_test, x_val, y_train, y_test, y_val = train_test_data(x, y)
    x_train, scaler = normalisation(x_train)
    x_test = scaler.transform(x_test)
    x_val = scaler.transform(x_val)
    return x_train, x_test, x_val, y_train, y_test, y_val, scaler

