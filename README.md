# Credit Card Fraud Detection

[![CI](https://github.com/merlinaarul/fraud-detection-ml/actions/workflows/CI.yml/badge.svg)](https://github.com/merlinaarul/fraud-detection-ml/actions)

An end-to-end machine learning project for credit card fraud detection,
covering data analysis, model development, experiment tracking,
automated testing, containerization and cloud deployment.

## Live Demo

- [Interactive API Documentation](https://fraud-detection-ml-s8cs.onrender.com/docs)
- [API Health Check](https://fraud-detection-ml-s8cs.onrender.com/health)

The application is hosted on Render's free tier.
The first request may take longer after a period of inactivity.

## Project Overview

This project investigates supervised and unsupervised machine
learning approaches to detect fraudulent credit card transactions.

Three models are implemented and compared:

- Isolation Forest
- Autoencoder built with PyTorch
- Random Forest

The best-performing model is integrated into a REST API
and deployed using Docker and a CI/CD pipeline.

## Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud/)
published by the Machine Learning Group at ULB.

| Characteristic | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Input features | 30 |
| Fraud rate | 0.17% |

The input variables include 28 PCA-transformed features,
transaction time and transaction amount.

Due to severe class imbalance, precision, recall and
F1-score are prioritized over accuracy.

## Methodology

- Exploratory data analysis
- Stratified train/validation/test split (60/20/20)
- Feature standardization fitted exclusively on training data
- Model training and hyperparameter selection on validation data
- Evaluation on the test set
- Experiment tracking with MLflow
- Model serialization using Joblib
- API development and automated testing
- Containerization and cloud deployment

## Model Performance

### Test Set Results

| Model | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Isolation Forest | 26.27% | 31.63% | 28.70% |
| Autoencoder | 34.57% | 57.14% | 43.08% |
| **Random Forest** | **89.89%** | **81.63%** | **85.56%** |

### Fraud Detection Results

| Model | Detected frauds | Missed frauds | False positives |
|---|---:|---:|---:|
| Isolation Forest | 31 | 67 | 87 |
| Autoencoder | 56 | 42 | 106 |
| Random Forest | 80 | 18 | 9 |

Random Forest was selected for deployment because it achieved
the highest precision, recall and F1-score among the three models.

The selected configuration uses 250 decision trees and
balanced class weights.

## System Architecture

```mermaid
flowchart TD
    A[Credit Card Dataset] --> B[Data Preprocessing]
    B --> C[Isolation Forest]
    B --> D[Autoencoder]
    B --> E[Random Forest]
    C --> F[Model Evaluation]
    D --> F
    E --> F
    F --> G[MLflow Experiment Tracking]
    F --> H[Selected Random Forest]
    H --> I[Joblib Artifacts]
    I --> J[FastAPI]
    J --> K[Docker]
    K --> L[Render Cloud Deployment]
```

## Notebooks

| Notebook | Description |
|---|---|
| [01 - EDA](notebook/01_eda.ipynb) | Data exploration and class imbalance |
| [02 - Isolation Forest](notebook/02_isolation_forest.ipynb) | Unsupervised anomaly detection |
| [03 - Autoencoder](notebook/03_autoencoder.ipynb) | Neural network anomaly detection |
| [04 - Random Forest](notebook/04_randomForest.ipynb) | Supervised classification and model selection |
| [05 - Inference](notebook/05_inferences.ipynb) | API integration and prediction examples |

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Visualization | Matplotlib, Seaborn |
| Experiment Tracking | MLflow |
| Model Serialization | Joblib |
| REST API | FastAPI, Pydantic |
| Automated Testing | Pytest |
| Containerization | Docker |
| CI/CD | GitHub Actions, Render |

## Project Structure

```text
fraud-detection-ml/
├── .github/workflows/
├── artifacts/
├── notebook/
├── src/
│   ├── api/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   └── models/
├── tests/
├── Dockerfile
├── requirements-api.txt
├── requirements-test.txt
└── README.md
```

## Running the API Locally

Clone the repository:

```bash
git clone https://github.com/merlinaarul/fraud-detection-ml.git
cd fraud-detection-ml
```

Create a Python 3.11 virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements-api.txt
```

Start the API:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Interactive documentation:

http://127.0.0.1:8000/docs

## API Usage

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Check API availability |
| POST | /predict | Predict whether a transaction is fraudulent |

Example request using synthetic input values:

```json
{
    "Time": 100.0,
    "Features": [
        0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0
    ],
    "Amount": 150.0
}
```

Example response:

```json
{
    "prediction": 0,
    "message": "the transaction is normal"
}
```

Prediction classes:

- 0: Legitimate transaction
- 1: Suspected fraud

## Docker

Build the image:

```bash
docker build -t fraud-detection-api:1.0 .
```

Run the container:

```bash
docker run --rm -p 127.0.0.1:8000:8000 fraud-detection-api:1.0
```

## Automated Testing

```bash
pip install -r requirements-test.txt
python -m pytest -v
```

The test suite covers:

- API health endpoint
- Valid prediction requests
- Invalid feature dimensions
- Missing required fields

## CI/CD Pipeline

GitHub Actions automatically executes the test suite
and verifies the Docker build on pushes and pull requests
targeting the main branch.

Render is configured to automatically deploy updates
after successful CI checks.

```mermaid
flowchart TD
    A[Git Push] --> B[GitHub Actions]
    B --> C[Install Dependencies]
    C --> D[Run Automated Tests]
    D --> E[Build Docker Image]
    E -->|Success| F[Render Deployment]
    D -->|Failure| G[Deployment Blocked]
    E -->|Failure| G
```

## Reproducing Model Experiments

Download the original dataset from Kaggle and place it at:

```text
data/raw/creditcard.csv
```

The training notebooks additionally require PyTorch,
MLflow, Matplotlib, Seaborn, Requests and Jupyter.

Start the MLflow tracking server on port 5000
before running the training notebooks.

The dataset and experiment tracking files are excluded
from the repository.

## Limitations and Future Improvements

This project is an educational proof of concept rather
than a production-ready banking fraud detection system.

The model requires numerical features consistent
with the original PCA-transformed training dataset.

The test set was consulted during iterative development.
A fresh independent dataset would be required for a
strictly independent assessment of generalization.

Future improvements include:

- Precision-recall curve and AUPRC evaluation
- Prediction probabilities
- Batch prediction support
- Model monitoring and data drift detection
- Automated retraining
- Authentication and API rate limiting
- Interactive dashboard for fraud analysis
- Fully pinned training dependencies

## Author

**Merlina Arul**

Computer Science Engineering Student

