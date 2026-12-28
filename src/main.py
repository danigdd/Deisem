from read_training_file import read_training_cic
from dataset_utils import train_test_validation
from dataset_utils import split_features_and_labels
from models.logistic_regression import train_logistic_regression

def main():
    full_training_df = read_training_cic()

    print("Adjusting dataset...")
    #Classifying each connection as 1 (anomaly) or 0 (benign)
    full_training_df["Target"] = (full_training_df["Label"] != "Benign").astype(int)
    print("Done")

    print("Splitting dataset...")
    train_df, test_df, validation_df = train_test_validation(full_training_df)

    X_train, y_train = split_features_and_labels(train_df)
    X_test, y_test = split_features_and_labels(test_df)
    X_val, y_val = split_features_and_labels(validation_df)

    print("Done")

    train_logistic_regression(X_train, y_train, X_test, y_test)



if __name__ == "__main__":
    main()