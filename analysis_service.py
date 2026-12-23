from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import create_model
from opencv_severity import estimate_severity


CLASSIFIER_SIZE = 192
MASK_COLORS = np.array(
    [
        [35, 43, 52],
        [50, 170, 105],
        [226, 77, 63],
    ],
    dtype=np.uint8,
)


def _classifier_tensor(rgb_image, device):
    resized = np.asarray(
        Image.fromarray(rgb_image).resize(
            (CLASSIFIER_SIZE, CLASSIFIER_SIZE),
            resample=Image.Resampling.BILINEAR,
        )
    )
    image = resized.astype(np.float32) / 255.0
    image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32))
    image = image / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)


class CitrusLeafAnalyzer:
    def __init__(
        self,
        classifier_checkpoint="runs/classification/best_model.pth",
        device=None,
        low_confidence_threshold=0.5,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.low_confidence_threshold = low_confidence_threshold

        classifier_checkpoint = Path(classifier_checkpoint)
        if not classifier_checkpoint.is_file():
            raise FileNotFoundError(
                f"Classification checkpoint not found: {classifier_checkpoint}"
            )

        classifier_data = torch.load(
            classifier_checkpoint,
            map_location=self.device,
            weights_only=False,
        )
        self.classes = classifier_data["classes"]
        self.classifier = create_model(
            num_classes=len(self.classes),
            pretrained=False,
        ).to(self.device)
        self.classifier.load_state_dict(classifier_data["model_state"])
        self.classifier.eval()

    @torch.inference_mode()
    def analyze_citrus_leaf(self, image):
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL image")

        rgb_image = np.asarray(image.convert("RGB"))
        if rgb_image.ndim != 3 or min(rgb_image.shape[:2]) == 0:
            raise ValueError("Image has invalid dimensions")

        classifier_input = _classifier_tensor(rgb_image, self.device)
        class_probabilities = torch.softmax(
            self.classifier(classifier_input), dim=1
        )[0]
        confidence, class_index = class_probabilities.max(dim=0)
        predicted_class = self.classes[class_index.item()]

        severity_report = estimate_severity(rgb_image, predicted_class)
        segmentation_mask = severity_report["segmentation_mask"]
        severity_percentage = severity_report["severity_percentage"]
        severity_category = severity_report["severity_grade"]
        disease_pixels = severity_report["estimated_diseased_area"]

        warnings = []
        confidence_value = float(confidence.item())
        if confidence_value < self.low_confidence_threshold:
            warnings.append(
                "Classification confidence is below 50%; treat the class prediction as uncertain."
            )
        warnings.extend(severity_report["warnings"])

        border_pixels = np.concatenate((
            segmentation_mask[0, :],
            segmentation_mask[-1, :],
            segmentation_mask[:, 0],
            segmentation_mask[:, -1],
        ))
        if np.any(border_pixels == 2):
            warnings.append(
                "The predicted diseased region touches the image edge. "
                "Background or neighboring leaves may be included; crop to "
                "one full leaf and analyze again."
            )

        predicts_healthy = "healthy" in predicted_class.casefold()
        if severity_percentage is None and severity_report["status"] != "low_confidence":
            warnings.append(
                "The leaf region could not be identified, so affected area could not be estimated."
            )
        elif severity_percentage is not None and predicts_healthy and disease_pixels > 0:
            warnings.append(
                "The classifier predicts a healthy leaf, but suspected regions were detected."
            )

        mask_visualization = MASK_COLORS[segmentation_mask]
        overlay_image = severity_report["overlay_image"]

        top_scores, top_indices = class_probabilities.topk(
            min(3, len(self.classes))
        )
        top_predictions = [
            {
                "class": self.classes[index],
                "confidence": float(score.item()),
            }
            for score, index in zip(top_scores, top_indices)
        ]

        if severity_percentage is None:
            interpretation = (
                f"The classifier predicts {predicted_class}, but no leaf area "
                "was segmented, so severity is unavailable."
            )
        else:
            interpretation = (
                f"The classifier predicts {predicted_class}. The severity estimate "
                f"flags {severity_percentage:.1f}% of the detected leaf area as "
                f"suspected disease ({severity_category})."
            )

        return {
            "predicted_class": predicted_class,
            "classification_confidence": confidence_value,
            "top_predictions": top_predictions,
            "severity_percentage": severity_percentage,
            "severity_category": severity_category,
            "severity_method": "opencv",
            "severity_report": severity_report,
            "segmentation_mask": segmentation_mask,
            "mask_visualization": mask_visualization,
            "overlay_image": overlay_image,
            "status": "warning" if warnings else "ok",
            "warnings": warnings,
            "interpretation": interpretation,
        }