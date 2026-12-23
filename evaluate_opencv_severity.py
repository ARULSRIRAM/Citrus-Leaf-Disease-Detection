import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from analysis_service import CitrusLeafAnalyzer
from severity_utils import severity_from_mask


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _new_metrics():
    return {
        "leaf_tp": 0,
        "leaf_fp": 0,
        "leaf_fn": 0,
        "disease_tp": 0,
        "disease_fp": 0,
        "disease_fn": 0,
        "severity_errors": [],
        "healthy_fp": 0,
        "healthy_leaf_pixels": 0,
        "healthy_images": 0,
        "healthy_positive_images": 0,
        "valid_estimates": 0,
        "total_images": 0,
    }


def _add_prediction(
    metrics,
    prediction,
    truth,
    predicted_percentage,
    actual_percentage,
    healthy,
):
    predicted_leaf = prediction > 0
    actual_leaf = truth > 0
    predicted_disease = prediction == 2
    actual_disease = truth == 2

    metrics["leaf_tp"] += int(np.count_nonzero(predicted_leaf & actual_leaf))
    metrics["leaf_fp"] += int(np.count_nonzero(predicted_leaf & ~actual_leaf))
    metrics["leaf_fn"] += int(np.count_nonzero(~predicted_leaf & actual_leaf))
    metrics["disease_tp"] += int(np.count_nonzero(predicted_disease & actual_disease))
    metrics["disease_fp"] += int(np.count_nonzero(predicted_disease & ~actual_disease))
    metrics["disease_fn"] += int(np.count_nonzero(~predicted_disease & actual_disease))
    metrics["total_images"] += 1

    if predicted_percentage is not None and actual_percentage is not None:
        metrics["severity_errors"].append(predicted_percentage - actual_percentage)
        metrics["valid_estimates"] += 1

    if healthy:
        metrics["healthy_images"] += 1
        metrics["healthy_fp"] += int(np.count_nonzero(predicted_disease))
        metrics["healthy_leaf_pixels"] += int(np.count_nonzero(actual_leaf))
        metrics["healthy_positive_images"] += int(np.any(predicted_disease))


def _report(name, metrics):
    disease_tp = metrics["disease_tp"]
    disease_fp = metrics["disease_fp"]
    disease_fn = metrics["disease_fn"]
    leaf_tp = metrics["leaf_tp"]
    leaf_fp = metrics["leaf_fp"]
    leaf_fn = metrics["leaf_fn"]
    disease_union = disease_tp + disease_fp + disease_fn
    disease_dice_denominator = 2 * disease_tp + disease_fp + disease_fn
    leaf_union = leaf_tp + leaf_fp + leaf_fn

    print(f"  {name} ({metrics['total_images']} images)")
    print(f"    Leaf IoU: {leaf_tp / leaf_union if leaf_union else 1.0:.4f}")
    print(
        "    Disease IoU: "
        f"{disease_tp / disease_union if disease_union else 1.0:.4f}"
    )
    print(
        "    Disease Dice: "
        f"{2 * disease_tp / disease_dice_denominator if disease_dice_denominator else 1.0:.4f}"
    )
    errors = np.asarray(metrics["severity_errors"], dtype=np.float64)
    if errors.size:
        print(
            "    Severity MAE: "
            f"{np.mean(np.abs(errors)):.2f} percentage points "
            f"({metrics['valid_estimates']}/{metrics['total_images']} available)"
        )
    else:
        print("    Severity MAE: unavailable (no valid estimates)")
    if metrics["healthy_images"]:
        healthy_rate = (
            metrics["healthy_fp"] / metrics["healthy_leaf_pixels"]
            if metrics["healthy_leaf_pixels"]
            else 0.0
        )
        image_rate = (
            metrics["healthy_positive_images"] / metrics["healthy_images"]
        )
        print(
            "    Healthy false positives: "
            f"{healthy_rate:.4%} leaf pixels, {image_rate:.2%} of healthy images"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate preliminary OpenCV severity against labeled masks."
    )
    parser.add_argument("--data", type=Path, default=Path("Severity_Dataset"))
    parser.add_argument(
        "--classifier-checkpoint",
        type=Path,
        default=Path("runs/classification/best_model.pth"),
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    image_dir = args.data / "images" / args.split
    mask_dir = args.data / "masks" / args.split
    metadata_path = args.data / "severity_dataset_metadata.csv"
    if not image_dir.is_dir() or not mask_dir.is_dir() or not metadata_path.is_file():
        parser.error("Image, mask, or severity metadata files are missing")

    classes = {}
    with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
        for row in csv.DictReader(metadata_file):
            if row["severity_split"] == args.split:
                classes[row["new_filename"]] = row["class"]

    pairs = [
        (path, mask_dir / f"{path.stem}.png", classes.get(path.name))
        for path in sorted(image_dir.iterdir())
        if path.suffix.lower() in IMAGE_EXTENSIONS
        and (mask_dir / f"{path.stem}.png").is_file()
        and classes.get(path.name)
    ]
    if not pairs:
        parser.error(f"No labeled image/mask pairs found in split {args.split!r}")

    analyzer = CitrusLeafAnalyzer(args.classifier_checkpoint)
    metrics = _new_metrics()
    by_class = defaultdict(_new_metrics)

    for image_path, mask_path, actual_class in pairs:
        bgr_image = cv2.imread(str(image_path))
        truth = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if bgr_image is None or truth is None:
            raise ValueError(f"Could not read image/mask pair: {image_path.name}")
        if not np.isin(truth, (0, 1, 2)).all():
            raise ValueError(f"Mask {mask_path} contains labels outside 0, 1, and 2")

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        truth = cv2.resize(
            truth,
            (rgb_image.shape[1], rgb_image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8)
        result = analyzer.analyze_citrus_leaf(Image.fromarray(rgb_image))
        severity_report = result["severity_report"]
        if severity_report["predicted_class"] != result["predicted_class"]:
            raise AssertionError("OpenCV severity changed the classifier prediction")

        actual_percentage, actual_grade = severity_from_mask(truth)
        actual_percentage = (
            actual_percentage if actual_grade != "Unknown" else None
        )
        _add_prediction(
            metrics,
            severity_report["segmentation_mask"],
            truth,
            severity_report["severity_percentage"],
            actual_percentage,
            "healthy" in actual_class.casefold(),
        )
        _add_prediction(
            by_class[actual_class],
            severity_report["segmentation_mask"],
            truth,
            severity_report["severity_percentage"],
            actual_percentage,
            "healthy" in actual_class.casefold(),
        )

    print(f"Split: {args.split} ({len(pairs)} labeled images)")
    print("Manual masks are comparison references, not validated field ground truth.")
    _report("OpenCV preliminary", metrics)
    print("By reference class:")
    for class_name in sorted(by_class):
        print(f"{class_name}:")
        _report("OpenCV preliminary", by_class[class_name])


if __name__ == "__main__":
    main()