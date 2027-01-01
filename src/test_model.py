from utils.load_model import load_model
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
)


def calculate_accuracy(model, X_test_scaled, y_test):
    y_preds = model.predict(X_test_scaled)
    return accuracy_score(y_pred=y_preds, y_true=y_test)


def calculate_confusion_matrix(model, X_test_scaled, y_test):
    y_preds = model.predict(X_test_scaled)
    return confusion_matrix(y_pred=y_preds, y_true=y_test)


def calculate_precision(model, X_test_scaled, y_test, average="binary"):
    y_preds = model.predict(X_test_scaled)
    return precision_score(y_pred=y_preds, y_true=y_test, average=average)


def calculate_recall(model, X_test_scaled, y_test, average="binary"):
    y_preds = model.predict(X_test_scaled)
    return recall_score(y_pred=y_preds, y_true=y_test, average=average)


def calculate_f1(model, X_test_scaled, y_test, average="binary"):
    y_preds = model.predict(X_test_scaled)
    return f1_score(y_pred=y_preds, y_true=y_test, average=average)


def calculate_roc_auc(model, X_test_scaled, y_test, multi_class="ovr"):
    y_probs = model.predict_proba(X_test_scaled)
    if y_probs.shape[1] == 2:
        return roc_auc_score(y_true=y_test, y_score=y_probs[:, 1]) #prob of positive class (anomalous connection)
    return roc_auc_score(y_true=y_test, y_score=y_probs, multi_class=multi_class)


def calculate_average_precision(model, X_test_scaled, y_test):
    y_probs = model.predict_proba(X_test_scaled)
    if y_probs.shape[1] == 2:
        return average_precision_score(y_true=y_test, y_score=y_probs[:, 1])
    return average_precision_score(y_true=y_test, y_score=y_probs)


def calculate_log_loss(model, X_test_scaled, y_test):
    y_probs = model.predict_proba(X_test_scaled)
    return log_loss(y_true=y_test, y_pred=y_probs)
