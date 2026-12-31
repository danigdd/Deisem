from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pandas as pd
import time
import pickle


def train_logistic_regression(
    X_train_scaled: pd.DataFrame,
    y_train: pd.Series,
    X_test_scaled : pd.DataFrame,
    y_test : pd.Series
):

    model = LogisticRegression(
        class_weight='balanced',
        solver='lbfgs',
        max_iter=1000,
        random_state=42,
        verbose=1
    )

    print("Starting Logistic Regression training...", flush=True)

    start = time.time()

    model.fit(X_train_scaled, y_train)

    elapsed = time.time() - start

    print(f"\nTraining completed in {elapsed:.2f} seconds")
    print(f"Iterations used: {model.n_iter_}")

    with open('logistic_regression.pkl', 'wb') as f:
        pickle.dump(model, f)
    





