from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pandas as pd
import time

def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
):
    scaler = StandardScaler()

    X_trained_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(
        class_weight='balanced',
        solver='lbfgs',
        max_iter=1000,
        random_state=42,
        verbose=1
    )

    print("Starting Logistic Regression training...", flush=True)

    start = time.time()

    model.fit(X_trained_scaled, y_train)

    elapsed = time.time() - start

    print(f"\nTraining completed in {elapsed:.2f} seconds")
    print(f"Iterations used: {model.n_iter_}")



