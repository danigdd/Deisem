from sklearn.model_selection import train_test_split
import pandas as pd

def train_test_validation(dataframe_to_split : pd.DataFrame):
    #70% 20% 10%
    train_files, holdout_files = train_test_split(dataframe_to_split, test_size=0.30, random_state=42)
    test_files, validation_files = train_test_split(holdout_files, test_size=1/3, random_state=42)

    return train_files, test_files, validation_files