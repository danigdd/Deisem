from read_training_file import read_training_cic
from dataset_utils import train_test_validation
from dataset_utils import split_features_and_labels

def main():
    full_training_df = read_training_cic()

    print("Adjusting dataset...")
    #Classifying each connection as 1 (anomaly) or 0 (benign)
    full_training_df["Target"] = (full_training_df["Label"] != "Benign").astype(int)
    print("Done")

    print("Splitting dataset...")
    train_df, test_df, validation_df = train_test_validation(full_training_df)
    
    X_train, y_train = split_features_and_labels(train_df)
    print("Done")

if __name__ == "__main__":
    main()