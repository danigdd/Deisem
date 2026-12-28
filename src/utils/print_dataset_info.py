import pandas as pd

def print_dataset_info(dataset):
    if isinstance(dataset, pd.Series):
        print(f'{dataset.shape[0]} rows and 1 column')
    else:
        print(f'{dataset.shape[0]} rows and {dataset.shape[1]} columns')

    print(dataset.info())