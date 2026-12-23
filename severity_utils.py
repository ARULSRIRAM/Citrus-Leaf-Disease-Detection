import csv
from pathlib import Path

import cv2
import numpy as np


def severity_from_mask(mask):
    """
    mask labels:
      0 background
      1 leaf
      2 disease

    Returns disease percentage and severity label.
    """
    healthy_leaf_pixels = int((mask == 1).sum())
    disease_pixels = int((mask == 2).sum())
    total_leaf_pixels = healthy_leaf_pixels + disease_pixels

    if total_leaf_pixels == 0:
        return 0.0, "Unknown"

    percentage = 100.0 * disease_pixels / total_leaf_pixels

    if percentage == 0:
        label = "Healthy"
    elif percentage <= 25:
        label = "Mild"
    elif percentage <= 50:
        label = "Moderate"
    else:
        label = "Severe"

    return percentage, label


def save_severity_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image", "ground_truth_percent", "predicted_percent",
        "absolute_error", "ground_truth_label", "predicted_label"
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
