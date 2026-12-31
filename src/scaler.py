from sklearn.preprocessing import StandardScaler
import pandas as pd

def scale_data(X_train : pd.DataFrame, X_test : pd.DataFrame):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return scaler, X_train_scaled, X_test_scaled