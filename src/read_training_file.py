import pyarrow.parquet as pq
import pandas as pd
from tqdm import tqdm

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
    
except FileNotFoundError:
    print("Parquet training file not found.\nPlease download the file, put in the datasets folder and try again.")
    exit(1)