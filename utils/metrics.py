import csv
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score


class Metrics:
    def __init__(self):
        self.distances = []
        self.labels = []

    def update(self, distance: float, label: int):
        """label: 0 = genuine, 1 = imposter"""
        self.distances.append(distance)
        self.labels.append(label)

    def compute(self):
        y_scores = np.array(self.distances)
        y_true = np.array(self.labels)

        fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
        fnr = 1 - tpr

        eer_idx = np.nanargmin(np.absolute((fnr - fpr)))
        eer = fpr[eer_idx]
        eer_threshold = thresholds[eer_idx]
        auc = roc_auc_score(y_true, y_scores)

        return eer, auc, eer_threshold

    def reset(self):
        self.distances.clear()
        self.labels.clear()

    def save_to_csv(self, path, score_labels=None):
        """
        Save distances and labels to CSV.
        Optional: pass score_labels = [class_label1, class_label2, ...] to include class info
        """
        with open(path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Type', 'ClassLabel', 'Distance'])
            for i, (dist, label) in enumerate(zip(self.distances, self.labels)):
                label_str = 'Imposter' if label == 1 else 'Genuine'
                class_label = score_labels[i] if score_labels is not None else '-'
                writer.writerow([label_str, class_label, dist])


# Function to compute Euclidean distance
def euclidean_distance(x, y):
    return np.linalg.norm(x - y)