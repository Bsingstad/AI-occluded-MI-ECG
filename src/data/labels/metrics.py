from sklearn.metrics import precision_score, recall_score, confusion_matrix
import numpy as np


# Assuming you have true labels (y_true) and predicted probabilities (y_pred_probs)
# Convert predicted probabilities to class predictions
def compute_metrics(y_true, y_pred_probs, class_index):
    # Get predictions as class indices
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_true, axis=1)
    
    # Calculate precision and recall (sensitivity) for the specific class
    precision = precision_score(y_true, y_pred, labels=[class_index], average='macro')
    sensitivity = recall_score(y_true, y_pred, labels=[class_index], average='macro')
    
    # Calculate specificity
    cm = confusion_matrix(y_true, y_pred, labels=np.unique(y_true))
    true_negatives = np.sum(cm) - (np.sum(cm[class_index, :]) + np.sum(cm[:, class_index]) - cm[class_index, class_index])
    false_positives = np.sum(cm[:, class_index]) - cm[class_index, class_index]
    specificity = true_negatives / (true_negatives + false_positives)

    return precision, sensitivity, specificity
