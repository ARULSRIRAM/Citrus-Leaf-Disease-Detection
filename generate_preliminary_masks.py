"""
Semi-automatic citrus disease mask generation.

Labels:
    0 = background
    1 = leaf
    2 = candidate diseased region

Input:
    Severity_Dataset/images/train
    Severity_Dataset/images/val
    Severity_Dataset/images/test

Output:
    Severity_Dataset/masks/train
    Severity_Dataset/masks/val
    Severity_Dataset/masks/test

Preview images:
    Severity_Dataset/previews/train
    Severity_Dataset/previews/val
    Severity_Dataset/previews/test

IMPORTANT:
The generated masks are preliminary masks.
They must be inspected/corrected before being treated as
ground-truth annotations.
"""

from pathlib import Path

import cv2
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = Path("Severity_Dataset")

IMAGE_DIR = BASE_DIR / "images"
MASK_DIR = BASE_DIR / "masks"
PREVIEW_DIR = BASE_DIR / "previews"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# HELPER: KEEP LARGER COMPONENTS
# ============================================================

def remove_small_components(mask, min_area):
    """
    Remove very small connected components.
    """

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    cleaned = np.zeros_like(mask)

    for label in range(1, num_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        if area >= min_area:

            cleaned[labels == label] = 255

    return cleaned


# ============================================================
# STEP 1: LEAF SEGMENTATION
# ============================================================

def segment_leaf(image):
    """
    Estimate the leaf region using HSV + LAB color information.

    Returns:
        binary mask
        255 = leaf
        0   = background
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    h, s, v = cv2.split(hsv)
    l, a, b = cv2.split(lab)

    # --------------------------------------------------------
    # Green-ish vegetation
    # --------------------------------------------------------

    green_mask = (
        (h >= 25) &
        (h <= 100) &
        (s >= 25) &
        (v >= 30)
    )

    green_mask = green_mask.astype(np.uint8) * 255

    # --------------------------------------------------------
    # Additional vegetation-like pixels
    #
    # Some diseased/yellow leaves may not be strongly green.
    # LAB helps capture them.
    # --------------------------------------------------------

    lab_leaf = (
        (s >= 20) &
        (v >= 25)
    ).astype(np.uint8) * 255

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    leaf_mask = cv2.bitwise_or(
        green_mask,
        lab_leaf
    )

    # --------------------------------------------------------
    # Morphological cleanup
    # --------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    leaf_mask = cv2.morphologyEx(
        leaf_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    leaf_mask = cv2.morphologyEx(
        leaf_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    # --------------------------------------------------------
    # Keep large regions
    # --------------------------------------------------------

    h_img, w_img = image.shape[:2]

    min_area = int(
        h_img * w_img * 0.02
    )

    leaf_mask = remove_small_components(
        leaf_mask,
        min_area
    )

    # --------------------------------------------------------
    # If several components remain, keep largest
    # --------------------------------------------------------

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        leaf_mask,
        connectivity=8
    )

    if num_labels > 1:

        largest_label = 1
        largest_area = 0

        for label in range(1, num_labels):

            area = stats[label, cv2.CC_STAT_AREA]

            if area > largest_area:

                largest_area = area
                largest_label = label

        leaf_mask = np.zeros_like(leaf_mask)

        leaf_mask[
            labels == largest_label
        ] = 255

    # --------------------------------------------------------
    # Fill holes inside leaf
    # --------------------------------------------------------

    contours, _ = cv2.findContours(
        leaf_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    filled = np.zeros_like(leaf_mask)

    if contours:

        largest_contour = max(
            contours,
            key=cv2.contourArea
        )

        cv2.drawContours(
            filled,
            [largest_contour],
            -1,
            255,
            thickness=cv2.FILLED
        )

    return filled


# ============================================================
# STEP 2: DISEASE CANDIDATE DETECTION
# ============================================================

def detect_disease_candidates(image, leaf_mask):
    """
    Detect pixels that are potentially diseased.

    Uses color deviation from the dominant leaf appearance.

    This is deliberately conservative and is intended to
    generate candidate regions for manual correction.
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    h, s, v = cv2.split(hsv)
    l, a, b = cv2.split(lab)

    leaf_pixels = leaf_mask > 0

    if np.sum(leaf_pixels) == 0:

        return np.zeros_like(leaf_mask)

    # --------------------------------------------------------
    # Calculate median leaf color
    # --------------------------------------------------------

    median_h = np.median(h[leaf_pixels])
    median_s = np.median(s[leaf_pixels])
    median_v = np.median(v[leaf_pixels])

    median_l = np.median(l[leaf_pixels])
    median_a = np.median(a[leaf_pixels])
    median_b = np.median(b[leaf_pixels])

    # --------------------------------------------------------
    # Color distance from dominant leaf appearance
    # --------------------------------------------------------

    color_distance = np.sqrt(
        (
            (l.astype(np.float32) - median_l) ** 2
        )
        +
        (
            (a.astype(np.float32) - median_a) ** 2
        )
        +
        (
            (b.astype(np.float32) - median_b) ** 2
        )
    )

    # --------------------------------------------------------
    # Dark regions
    #
    # Useful for black spots, necrotic regions, etc.
    # --------------------------------------------------------

    dark_region = (
        v < median_v * 0.72
    )

    # --------------------------------------------------------
    # Very yellow / brown deviation
    #
    # Helps detect some chlorotic/necrotic regions.
    # --------------------------------------------------------

    yellow_brown = (
        (
            (h >= 10) &
            (h <= 40)
        )
        &
        (s >= 35)
        &
        (v >= 40)
    )

    # --------------------------------------------------------
    # Strong LAB color deviation
    # --------------------------------------------------------

    color_deviation = (
        color_distance > 25
    )

    # --------------------------------------------------------
    # Combine disease candidates
    # --------------------------------------------------------

    disease = (
        dark_region
        |
        yellow_brown
        |
        color_deviation
    )

    disease = disease.astype(np.uint8) * 255

    # Only allow disease inside the leaf
    disease = cv2.bitwise_and(
        disease,
        leaf_mask
    )

    # --------------------------------------------------------
    # Morphological cleanup
    # --------------------------------------------------------

    kernel_small = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    kernel_medium = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    disease = cv2.morphologyEx(
        disease,
        cv2.MORPH_OPEN,
        kernel_small,
        iterations=1
    )

    disease = cv2.morphologyEx(
        disease,
        cv2.MORPH_CLOSE,
        kernel_medium,
        iterations=1
    )

    # --------------------------------------------------------
    # Remove tiny noise
    # --------------------------------------------------------

    h_img, w_img = image.shape[:2]

    min_area = max(
        10,
        int(h_img * w_img * 0.0001)
    )

    disease = remove_small_components(
        disease,
        min_area
    )

    return disease


# ============================================================
# STEP 3: CREATE 3-CLASS MASK
# ============================================================

def create_mask(image):

    # --------------------------------------------------------
    # Leaf segmentation
    # --------------------------------------------------------

    leaf_mask = segment_leaf(image)

    # --------------------------------------------------------
    # Disease candidates
    # --------------------------------------------------------

    disease_mask = detect_disease_candidates(
        image,
        leaf_mask
    )

    # --------------------------------------------------------
    # Create final 3-class mask
    #
    # 0 = background
    # 1 = leaf
    # 2 = disease
    # --------------------------------------------------------

    mask = np.zeros(
        leaf_mask.shape,
        dtype=np.uint8
    )

    mask[leaf_mask > 0] = 1

    mask[disease_mask > 0] = 2

    return mask, leaf_mask, disease_mask


# ============================================================
# STEP 4: CREATE PREVIEW
# ============================================================

def create_preview(image, mask):

    # Make a copy of the original image
    preview = image.copy()

    # --------------------------------------------------------
    # Create colored overlays
    # --------------------------------------------------------

    # Green overlay for leaf
    leaf_overlay = np.zeros_like(image)
    leaf_overlay[:, :, 1] = 255

    # Red overlay for disease
    disease_overlay = np.zeros_like(image)
    disease_overlay[:, :, 2] = 255

    # --------------------------------------------------------
    # Blend leaf region
    # --------------------------------------------------------

    leaf_pixels = mask == 1

    if np.any(leaf_pixels):

        blended_leaf = cv2.addWeighted(
            image,
            0.55,
            leaf_overlay,
            0.45,
            0
        )

        preview[leaf_pixels] = blended_leaf[leaf_pixels]

    # --------------------------------------------------------
    # Blend disease region
    # --------------------------------------------------------

    disease_pixels = mask == 2

    if np.any(disease_pixels):

        blended_disease = cv2.addWeighted(
            image,
            0.40,
            disease_overlay,
            0.60,
            0
        )

        preview[disease_pixels] = blended_disease[disease_pixels]

    # --------------------------------------------------------
    # Add legend
    # --------------------------------------------------------

    cv2.rectangle(
        preview,
        (10, 10),
        (300, 90),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        preview,
        "GREEN = Leaf",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.putText(
        preview,
        "RED = Disease candidate",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 255),
        2
    )

    return preview


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(split):

    image_dir = IMAGE_DIR / split
    mask_dir = MASK_DIR / split
    preview_dir = PREVIEW_DIR / split

    mask_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    preview_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not image_dir.exists():

        print(
            f"WARNING: {image_dir} does not exist."
        )

        return

    image_paths = sorted([
        p
        for p in image_dir.iterdir()
        if (
            p.is_file()
            and p.suffix.lower()
            in IMAGE_EXTENSIONS
        )
    ])

    print()
    print("=" * 70)
    print(f"PROCESSING: {split.upper()}")
    print("=" * 70)

    print(
        f"Images found: {len(image_paths)}"
    )

    for index, image_path in enumerate(
        image_paths,
        start=1
    ):

        print(
            f"[{index}/{len(image_paths)}] "
            f"{image_path.name}"
        )

        image = cv2.imread(
            str(image_path)
        )

        if image is None:

            print(
                "  WARNING: Could not read image."
            )

            continue

        # ----------------------------------------------------
        # Generate mask
        # ----------------------------------------------------

        mask, leaf_mask, disease_mask = create_mask(
            image
        )

        # ----------------------------------------------------
        # Save mask
        # ----------------------------------------------------

        mask_path = (
            mask_dir /
            f"{image_path.stem}.png"
        )

        cv2.imwrite(
            str(mask_path),
            mask
        )

        # ----------------------------------------------------
        # Save preview
        # ----------------------------------------------------

        preview = create_preview(
            image,
            mask
        )

        preview_path = (
            preview_dir /
            f"{image_path.stem}.jpg"
        )

        cv2.imwrite(
            str(preview_path),
            preview
        )

    print(
        f"\nFinished {split}."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SEMI-AUTOMATIC CITRUS DISEASE MASK GENERATOR")
    print("=" * 70)

    print()
    print(
        "0 = Background"
    )
    print(
        "1 = Leaf"
    )
    print(
        "2 = Disease candidate"
    )

    print()
    print(
        "WARNING: These are preliminary masks."
    )

    print(
        "Inspect/correct them before training."
    )

    # --------------------------------------------------------
    # Process all splits
    # --------------------------------------------------------

    for split in [
        "train",
        "val",
        "test"
    ]:

        process_split(split)

    print()
    print("=" * 70)
    print("MASK GENERATION COMPLETED")
    print("=" * 70)

    print()
    print(
        f"Masks:    {MASK_DIR.resolve()}"
    )

    print(
        f"Previews:  {PREVIEW_DIR.resolve()}"
    )

    print()
    print(
        "Next step:"
    )

    print(
        "Inspect the preview images and correct"
    )

    print(
        "incorrect disease regions before training."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()