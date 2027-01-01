from utils.load_model import load_model
from sklearn.metrics import accuracy_score


def calculate_accuracy(model_name : str, X_test_scaled, y_test):
    model = load_model(model_name)
    y_preds = model.predict(X_test_scaled)

    print(f'Accuracy of the model {model_name} is {accuracy_score(y_pred=y_preds, y_true=y_test)}')