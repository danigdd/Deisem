from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pandas as pd

scaler = StandardScaler()

def train_logistic_regression(dataframe_to_train : pd.DataFrame):
    #scale the data
    scaler.fit(dataframe_to_train)

    logisticRegressionModel = LogisticRegression(
        C = 1.0,
        class_weight='balanced',
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )

    
