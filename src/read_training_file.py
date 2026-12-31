import pyarrow.parquet as pq
import pandas as pd
from tqdm import tqdm
from utils.print_dataset_info import print_dataset_info
import numpy as np

def read_training_cic() -> pd.DataFrame:
    try:
        parquet_file = pq.ParquetFile("datasets/cic-collection.parquet")

        #Show a progress bar by reading the parquet file in chunks
        #Idea: Dataset is too heavy. We could select only the first 100k rows, but as this dataset is cleaned, it will not be accurate data
        # We iter in batches over the dataset. 
        # For each batch, we assign a probability of 'being chosen' to each row. This probability will be 100.000/9.167.581
        # where 100.000 can be changed to the desired number of rows to be randomly selected.
        # Then, we generate a random number between 0 and 1. If the number is greater than the previous probability, 
        # we do not select the row. Otherwise, we select it and append it to our dataframe for the current batch.
        # When all iterations are done, we use pd.concat
        
        # full_training_df = pd.concat([
        #     batch.to_pandas() 
        #     for batch in tqdm(
        #         parquet_file.iter_batches(batch_size=100000),
        #         desc= "Reading CIC dataset...", total=92
        #         )
        #         ], ignore_index=True)

        rng = np.random.default_rng(42)
        sample_probability = 100_000 / 9_167_581
        selected = []

        for batch in parquet_file.iter_batches(batch_size=100_000):
            batch_df = batch.to_pandas()
            mask = rng.random(len(batch_df)) < sample_probability
            selected.append(batch_df.loc[mask])

        full_training_df = pd.concat(selected, ignore_index=True)

        if full_training_df.empty:
            print("An error has occurred trying to read the dataset.\n Please try again")
            exit(1)

        print_dataset_info(full_training_df)
        return full_training_df
    except FileNotFoundError:
        print("Parquet training file not found.\nPlease download the file, put in the datasets folder and try again.")
        exit(1)

