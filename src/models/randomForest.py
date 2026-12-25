from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
    
def random_forest_pipeline(nb_arbres, x_train, y_train, x_test):
    pipeline = Pipeline([("model", RandomForestClassifier(n_estimators=nb_arbres, class_weight="balanced", random_state=42))])
    pipeline.fit(x_train, y_train)
    y_predicted = pipeline.predict(x_test)
    return pipeline, y_predicted