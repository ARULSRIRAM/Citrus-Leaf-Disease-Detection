from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class SeverityThresholds:
    mild_max: float = 25.0
    moderate_max: float = 50.0


@dataclass(frozen=True)
class OpenCVSeverityConfig:
    thresholds: SeverityThresholds = field(default_factory=SeverityThresholds)
    max_processing_side: int = 900
    minimum_leaf_fraction: float = 0.02
    minimum_lesion_fraction: float = 0.00008
    minimum_lesion_pixels: int = 8
    minimum_saturation: int = 24
    grabcut_iterations: int = 3


def _is_healthy_class(predicted_class):
    return "healthy" in str(predicted_class).casefold()


def _severity_grade(percentage, thresholds):
    if percentage == 0:
        return "Healthy"
    if percentage <= thresholds.mild_max:
        return "Mild"
    if percentage <= thresholds.moderate_max:
        return "Moderate"
    return "Severe"


def _resize_for_processing(rgb_image, maximum_side):
    height, width = rgb_image.shape[:2]
    scale = min(1.0, maximum_side / max(height, width))
    if scale == 1.0:
        return rgb_image.copy()
    return cv2.resize(
        rgb_image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _largest_filled_component(binary_mask, minimum_area):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary_mask > 0).astype(np.uint8),
        connectivity=8,
    )
    if count <= 1:
        return np.zeros_like(binary_mask)

    component_areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(component_areas)) + 1
    if int(stats[largest_label, cv2.CC_STAT_AREA]) < minimum_area:
        return np.zeros_like(binary_mask)

    component = (labels == largest_label).astype(np.uint8)
    contours, _ = cv2.findContours(
        component,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    filled = np.zeros_like(binary_mask)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled


def _leaf_mask(rgb_image, config):
    height, width = rgb_image.shape[:2]
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    border_width = max(2, round(min(height, width) * 0.04))
    border = np.zeros((height, width), dtype=bool)
    border[:border_width, :] = True
    border[-border_width:, :] = True
    border[:, :border_width] = True
    border[:, -border_width:] = True

    border_lab = lab[border].astype(np.float32)
    border_hsv = hsv[border]
    background_lab = np.median(border_lab, axis=0)
    background_distance = np.linalg.norm(
        lab.astype(np.float32) - background_lab,
        axis=2,
    )
    saturation_floor = int(
        np.clip(
            max(
                config.minimum_saturation,
                np.percentile(border_hsv[:, 1], 75) + 10,
            ),
            config.minimum_saturation,
            90,
        )
    )

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    chromatic_leaf = (
        (hue <= 110)
        & (saturation >= saturation_floor)
        & (background_distance >= 14)
    )
    contrasting_leaf = (
        (saturation >= max(18, saturation_floor - 8))
        & (background_distance >= 24)
    )
    candidates = chromatic_leaf | contrasting_leaf

    grabcut_mask = np.where(
        candidates,
        cv2.GC_PR_FGD,
        cv2.GC_PR_BGD,
    ).astype(np.uint8)
    strong_foreground = (
        candidates
        & (saturation >= max(52, saturation_floor + 20))
        & (background_distance >= 28)
    )
    if not np.any(strong_foreground) and np.any(candidates):
        candidate_scores = background_distance[candidates]
        seed_threshold = np.percentile(candidate_scores, 90)
        strong_foreground = candidates & (background_distance >= seed_threshold)
    grabcut_mask[strong_foreground] = cv2.GC_FGD

    edge_background = border & (background_distance < 14)
    grabcut_mask[edge_background] = cv2.GC_BGD
    try:
        cv2.grabCut(
            rgb_image,
            grabcut_mask,
            None,
            np.zeros((1, 65), dtype=np.float64),
            np.zeros((1, 65), dtype=np.float64),
            config.grabcut_iterations,
            cv2.GC_INIT_WITH_MASK,
        )
        foreground = np.isin(
            grabcut_mask,
            (cv2.GC_FGD, cv2.GC_PR_FGD),
        )
    except cv2.error:
        foreground = candidates

    kernel_size = max(3, round(min(height, width) * 0.012) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    foreground = cv2.morphologyEx(
        foreground.astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel,
    )
    minimum_area = max(16, round(height * width * config.minimum_leaf_fraction))
    return _largest_filled_component(foreground, minimum_area)


def _disease_candidates(rgb_image, leaf_mask, predicted_class, config):
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    height, width = leaf_mask.shape
    kernel_size = max(3, min(31, round(min(height, width) * 0.06) | 1))
    local_lab = cv2.medianBlur(lab, kernel_size)
    local_difference = np.linalg.norm(
        lab.astype(np.float32) - local_lab.astype(np.float32),
        axis=2,
    )

    leaf_pixels = leaf_mask > 0
    leaf_luminance = lab[:, :, 0][leaf_pixels]
    if not leaf_luminance.size:
        return np.zeros_like(leaf_mask)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    luminance = lab[:, :, 0]
    brown = (
        (hue <= 25)
        & (saturation >= 32)
        & (value <= 225)
        & (
            (local_difference >= 10)
            | ((saturation >= 45) & (value <= 190))
        )
    )
    dark_threshold = max(24, float(np.percentile(leaf_luminance, 8)) - 18)
    dark = (luminance <= dark_threshold) & (local_difference >= 10)
    yellow_hue = (
        (hue >= 15)
        & (hue <= 43)
        & (saturation >= 28)
    )
    local_chlorosis = (
        yellow_hue
        & (lab[:, :, 2].astype(np.int16) - local_lab[:, :, 2].astype(np.int16) >= 7)
        & (local_difference >= 13)
    )
    pale_stippling = (
        (luminance.astype(np.int16) - local_lab[:, :, 0].astype(np.int16) >= 18)
        & (local_difference >= 20)
    )

    class_name = str(predicted_class).casefold().replace("_", " ")
    candidates = brown | dark | local_chlorosis
    if "greening" in class_name or "huanglongbing" in class_name:
        leaf_b = lab[:, :, 2][leaf_pixels]
        chlorotic_baseline = float(np.median(leaf_b)) + 8
        class_chlorosis = (
            yellow_hue
            & (lab[:, :, 2] >= chlorotic_baseline)
            & (local_difference >= 8)
        )
        candidates |= class_chlorosis
    elif "spider" in class_name:
        candidates |= pale_stippling
    elif "canker" in class_name:
        candidates |= pale_stippling & yellow_hue

    candidates &= leaf_pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidates = cv2.morphologyEx(
        candidates.astype(np.uint8),
        cv2.MORPH_OPEN,
        kernel,
    )

    minimum_area = max(
        config.minimum_lesion_pixels,
        round(int(leaf_pixels.sum()) * config.minimum_lesion_fraction),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates,
        connectivity=8,
    )
    filtered = np.zeros_like(candidates)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= minimum_area:
            filtered[labels == label] = 1
    return filtered


def estimate_severity(rgb_image, predicted_class, config=None):
    """Return preliminary CV severity masks and report for an RGB image."""
    config = config or OpenCVSeverityConfig()
    rgb_image = np.asarray(rgb_image)
    if (
        rgb_image.ndim != 3
        or rgb_image.shape[2] != 3
        or min(rgb_image.shape[:2]) == 0
    ):
        raise ValueError("rgb_image must have non-empty RGB image dimensions")
    if not np.issubdtype(rgb_image.dtype, np.integer):
        raise TypeError("rgb_image must contain integer pixel values")
    rgb_image = np.clip(rgb_image, 0, 255).astype(np.uint8, copy=False)

    processing_image = _resize_for_processing(
        rgb_image,
        config.max_processing_side,
    )
    processing_leaf_mask = _leaf_mask(processing_image, config)
    if processing_leaf_mask.shape != rgb_image.shape[:2]:
        leaf_mask = cv2.resize(
            processing_leaf_mask,
            (rgb_image.shape[1], rgb_image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        leaf_mask = processing_leaf_mask

    leaf_mask = (leaf_mask > 0).astype(np.uint8)
    if _is_healthy_class(predicted_class):
        disease_mask = np.zeros_like(leaf_mask)
        severity_percentage = 0.0
        severity_grade = "Healthy"
        status = "preliminary"
        warnings = [
            "Severity is set to 0% by the Healthy Lemon Leaf class rule; verify the class prediction.",
            "Color and texture cues are preliminary estimates, not validated disease measurements.",
        ]
    elif int(leaf_mask.sum()) == 0:
        disease_mask = np.zeros_like(leaf_mask)
        severity_percentage = None
        severity_grade = "Unknown"
        status = "estimation_failed"
        warnings = [
            "A leaf region could not be isolated; severity is unavailable rather than reported as zero.",
        ]
    else:
        processing_disease_mask = _disease_candidates(
            processing_image,
            processing_leaf_mask,
            predicted_class,
            config,
        )
        if processing_disease_mask.shape != rgb_image.shape[:2]:
            disease_mask = cv2.resize(
                processing_disease_mask,
                (rgb_image.shape[1], rgb_image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            disease_mask = processing_disease_mask
        disease_mask = (disease_mask > 0).astype(np.uint8) & leaf_mask
        leaf_area = int(np.count_nonzero(leaf_mask))
        disease_area = int(np.count_nonzero(disease_mask))
        if disease_area == 0:
            severity_percentage = None
            severity_grade = "Unknown"
            status = "low_confidence"
            warnings = [
                "No lesion candidates were detected; severity is unavailable rather than reported as zero.",
                "Color and texture cues are preliminary estimates, not validated disease measurements.",
            ]
        else:
            severity_percentage = float(
                np.clip(100.0 * disease_area / leaf_area, 0.0, 100.0)
            )
            severity_grade = _severity_grade(
                severity_percentage,
                config.thresholds,
            )
            status = "preliminary"
            warnings = [
                "Suspected regions are color/texture candidates and may include veins, shadows, or healthy tissue.",
                "Color and texture cues are preliminary estimates, not validated disease measurements.",
            ]

    segmentation_mask = np.zeros_like(leaf_mask, dtype=np.uint8)
    segmentation_mask[leaf_mask > 0] = 1
    segmentation_mask[disease_mask > 0] = 2
    overlay_image = rgb_image.copy()
    overlay_image[disease_mask > 0] = (
        overlay_image[disease_mask > 0].astype(np.float32) * 0.45
        + np.array([226, 77, 63], dtype=np.float32) * 0.55
    ).astype(np.uint8)

    return {
        "method": "opencv",
        "predicted_class": predicted_class,
        "leaf_mask": leaf_mask * 255,
        "disease_mask": disease_mask * 255,
        "segmentation_mask": segmentation_mask,
        "overlay_image": overlay_image,
        "total_leaf_area": int(np.count_nonzero(leaf_mask)),
        "estimated_diseased_area": int(np.count_nonzero(disease_mask)),
        "severity_percentage": severity_percentage,
        "severity_grade": severity_grade,
        "reliability": "preliminary" if status == "preliminary" else "low",
        "status": status,
        "warnings": warnings,
    }