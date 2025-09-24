from sklearn.metrics import accuracy_score, f1_score, classification_report
from typing import Dict, Any

def evaluate_preds(y_true, y_pred) -> Dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")  # Added weighted F1 score
    report = classification_report(y_true, y_pred, digits=4)
    return {
        "accuracy": acc, 
        "f1_macro": f1_macro, 
        "f1_weighted": f1_weighted,  # Added to return dictionary
        "report": report
    }