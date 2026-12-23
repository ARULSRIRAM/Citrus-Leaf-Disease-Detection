from pathlib import Path
import cv2
import csv


# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = Path("Severity_Dataset")

MASK_DIR = BASE_DIR / "masks"

OUTPUT_CSV = BASE_DIR / "severity_area.csv"


# ============================================================
# MASK LABELS
# ============================================================

BACKGROUND = 0
LEAF = 1
DISEASE = 2


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(split, writer):

    mask_dir = MASK_DIR / split

    if not mask_dir.exists():
        print(f"WARNING: {mask_dir} does not exist.")
        return

    mask_paths = sorted(mask_dir.glob("*.png"))

    print()
    print("=" * 70)
    print(f"PROCESSING: {split.upper()}")
    print("=" * 70)

    print(f"Masks found: {len(mask_paths)}")

    for index, mask_path in enumerate(mask_paths, start=1):

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            print(f"Could not read: {mask_path.name}")
            continue

        # ----------------------------------------------------
        # Count pixels
        # ----------------------------------------------------

        background_pixels = int((mask == BACKGROUND).sum())
        leaf_pixels = int((mask == LEAF).sum())
        disease_pixels = int((mask == DISEASE).sum())

        # ----------------------------------------------------
        # Calculate disease area percentage
        # ----------------------------------------------------

        if leaf_pixels > 0:

            disease_area_percent = (
                disease_pixels / leaf_pixels
            ) * 100

            status = "OK"

        else:

            disease_area_percent = 0.0

            status = "CHECK_NO_LEAF"

        # ----------------------------------------------------
        # Save to CSV
        # ----------------------------------------------------

        writer.writerow([
            split,
            mask_path.name,
            background_pixels,
            leaf_pixels,
            disease_pixels,
            round(disease_area_percent, 4),
            status
        ])

        # ----------------------------------------------------
        # Terminal output
        # ----------------------------------------------------

        print(
            f"[{index}/{len(mask_paths)}] "
            f"{mask_path.name} | "
            f"Leaf: {leaf_pixels} | "
            f"Disease: {disease_pixels} | "
            f"Area: {disease_area_percent:.2f}% | "
            f"{status}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CITRUS DISEASE AREA CALCULATION")
    print("=" * 70)

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        # ----------------------------------------------------
        # CSV header
        # ----------------------------------------------------

        writer.writerow([
            "split",
            "image_name",
            "background_pixels",
            "leaf_pixels",
            "disease_pixels",
            "disease_area_percent",
            "status"
        ])

        # ----------------------------------------------------
        # Process train / val / test
        # ----------------------------------------------------

        for split in [
            "train",
            "val",
            "test"
        ]:

            process_split(
                split,
                writer
            )

    print()
    print("=" * 70)
    print("COMPLETED")
    print("=" * 70)

    print()
    print(f"CSV saved to:")
    print(OUTPUT_CSV.resolve())

    print()
    print("Next step:")
    print("Open severity_area.csv and check the disease_area_percent values.")
    print("Also inspect rows with CHECK_NO_LEAF.")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()