import pyarrow.parquet as pq
import pandas as pd
from tqdm import tqdm
from utils.print_dataset_info import print_dataset_info

def read_training_cic() -> pd.DataFrame:
    try:
        parquet_file = pq.ParquetFile("datasets/cic-collection.parquet")

        #Show a progress bar by reading the parquet file in chunks
        full_training_df = pd.concat([
            batch.to_pandas() 
            for batch in tqdm(
                parquet_file.iter_batches(batch_size=100000),
                desc= "Reading CIC dataset...", total=92
                )
                ], ignore_index=True)

        if full_training_df.empty:
            print("An error has occurred trying to read the dataset.\n Please try again")
            exit(1)

        print_dataset_info(full_training_df)
        return full_training_df
    except FileNotFoundError:
        print("Parquet training file not found.\nPlease download the file, put in the datasets folder and try again.")
        exit(1)

