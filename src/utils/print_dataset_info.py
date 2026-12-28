import pandas as pd

def print_dataset_info(dataset: pd.DataFrame):
    #General info
    print(f'{dataset.shape[0]} rows and {dataset.shape[1]} columns')
    print(dataset.info())