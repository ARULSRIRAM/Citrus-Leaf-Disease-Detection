import os
import random
import shutil
import csv
from pathlib import Path

# ============================================================
# SETTINGS
# ============================================================

# Main project folder
# Main project folder
PROJECT_DIR = Path.cwd()

# Existing classification dataset
SOURCE_DIR = PROJECT_DIR / "Dataset_Split"

# New severity dataset
OUTPUT_DIR = PROJECT_DIR / "Severity_Dataset"

# Number of images to randomly select from each class
IMAGES_PER_CLASS = 100

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Fixed seed so the same random selection can be reproduced
RANDOM_SEED = 42

# Supported image formats
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# Your 6 classes
CLASSES = [
    "Anthracnose",
    "Black_Spot",
    "Citrus_Canker",
    "Citrus_Greening_Huanglongbing",
    "Healthy Lemon Leaf",
    "Spider mites"
]


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for split in ["train", "val", "test"]:
    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DIR / "masks" / split).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# COLLECT ALL IMAGES FROM TRAIN / VAL / TEST
# ============================================================

random.seed(RANDOM_SEED)

metadata = []

print("=" * 70)
print("COLLECTING IMAGES")
print("=" * 70)

for class_name in CLASSES:

    all_images = []

    # Search in existing train, val and test folders
    for original_split in ["train", "val", "test"]:

        class_dir = SOURCE_DIR / original_split / class_name

        if not class_dir.exists():
            print(f"WARNING: Folder not found:")
            print(f"        {class_dir}")
            continue

        for file in class_dir.iterdir():

            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
                all_images.append({
                    "path": file,
                    "original_split": original_split
                })

    print(f"\n{class_name}")
    print(f"  Total available: {len(all_images)}")

    # --------------------------------------------------------
    # Check whether at least 100 images are available
    # --------------------------------------------------------

    if len(all_images) < IMAGES_PER_CLASS:
        raise ValueError(
            f"\nNot enough images for {class_name}!\n"
            f"Available: {len(all_images)}\n"
            f"Required: {IMAGES_PER_CLASS}"
        )

    # --------------------------------------------------------
    # Randomly select 100 images
    # --------------------------------------------------------

    selected_images = random.sample(
        all_images,
        IMAGES_PER_CLASS
    )

    # Shuffle selected images before splitting
    random.shuffle(selected_images)

    # --------------------------------------------------------
    # Calculate split sizes
    # --------------------------------------------------------

    train_count = int(IMAGES_PER_CLASS * TRAIN_RATIO)
    val_count = int(IMAGES_PER_CLASS * VAL_RATIO)

    # Remaining images go to test
    test_count = (
        IMAGES_PER_CLASS
        - train_count
        - val_count
    )

    train_images = selected_images[:train_count]

    val_images = selected_images[
        train_count:
        train_count + val_count
    ]

    test_images = selected_images[
        train_count + val_count:
    ]

    split_data = {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }

    print(f"  Selected: {len(selected_images)}")
    print(f"  Severity train: {len(train_images)}")
    print(f"  Severity val:   {len(val_images)}")
    print(f"  Severity test:  {len(test_images)}")

    # ========================================================
    # COPY AND RENAME
    # ========================================================

    for severity_split, images in split_data.items():

        for index, item in enumerate(images, start=1):

            source_file = item["path"]

            # Automatically generate a unique filename
            new_filename = (
                f"{class_name}_{index:03d}"
                f"{source_file.suffix.lower()}"
            )

            destination_file = (
                OUTPUT_DIR
                / "images"
                / severity_split
                / new_filename
            )

            # Copy image
            shutil.copy2(
                source_file,
                destination_file
            )

            # Save information for CSV
            metadata.append([
                new_filename,
                class_name,
                severity_split,
                str(source_file),
                item["original_split"]
            ])


# ============================================================
# SAVE METADATA CSV
# ============================================================

csv_path = OUTPUT_DIR / "severity_dataset_metadata.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "new_filename",
        "class",
        "severity_split",
        "original_path",
        "original_split"
    ])

    writer.writerows(metadata)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("SEVERITY DATASET CREATED SUCCESSFULLY")
print("=" * 70)

print("\nImages:")

for split in ["train", "val", "test"]:

    count = len(
        list(
            (OUTPUT_DIR / "images" / split).glob("*")
        )
    )

    print(f"  {split:5s}: {count} images")

print("\nExpected:")
print("  train: 420 images")
print("  val:    90 images")
print("  test:   90 images")
print("  TOTAL: 600 images")

print("\nMasks folders created:")
print(f"  {OUTPUT_DIR / 'masks'}")

print("\nMetadata:")
print(f"  {csv_path}")

print("\nOriginal Dataset_Split was NOT modified.")
print("=" * 70)