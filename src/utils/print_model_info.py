from test_model import (
    calculate_accuracy,
    calculate_confusion_matrix,
    calculate_precision,
    calculate_recall,
    calculate_f1,
    calculate_roc_auc,
    calculate_average_precision,
    calculate_log_loss,
)


def print_model_info(model, X_test_scaled, y_test):
    print(f"Accuracy: {calculate_accuracy(model, X_test_scaled, y_test):.4f}")
    print(f"Precision: {calculate_precision(model, X_test_scaled, y_test):.4f}")
    print(f"Recall: {calculate_recall(model, X_test_scaled, y_test):.4f}")
    print(f"F1 Score: {calculate_f1(model, X_test_scaled, y_test):.4f}")
    print(f"ROC AUC: {calculate_roc_auc(model, X_test_scaled, y_test):.4f}")
    print(f"Average Precision: {calculate_average_precision(model, X_test_scaled, y_test):.4f}")
    print(f"Log Loss: {calculate_log_loss(model, X_test_scaled, y_test):.4f}")
    print("Confusion Matrix:")
    print(calculate_confusion_matrix(model, X_test_scaled, y_test))
