from read_training_file import read_training_cic
from train_test_val import train_test_validation

def main():
    full_training_df = read_training_cic()
    train_df, test_df, validation_df = train_test_validation(full_training_df)
    

if __name__ == "__main__":
    main()