from sklearn.model_selection import train_test_split
from typing import Tuple
from utils.print_dataset_info import print_dataset_info
import pandas as pd

def train_test_validation(dataframe_to_split : pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    #70% 20% 10%
    train_files, holdout_files = train_test_split(dataframe_to_split, test_size=0.30, random_state=42)
    test_files, validation_files = train_test_split(holdout_files, test_size=1/3, random_state=42)

    return train_files, test_files, validation_files

def split_features_and_labels(dataframe_to_split : pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X_set = dataframe_to_split.drop(["Label", "ClassLabel", "Target"], axis=1)
    print_dataset_info(X_set)
    y_set = dataframe_to_split["Target"]
    print_dataset_info(y_set)
    
    return X_set, y_set