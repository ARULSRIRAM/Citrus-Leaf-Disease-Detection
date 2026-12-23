"""
Manual annotation tool for citrus disease severity masks.

Mask labels:
    0 = background
    1 = leaf tissue
    2 = diseased region

Dataset structure:

Severity_Dataset/
    images/
        train/
        val/
        test/

    masks/
        train/
        val/
        test/

Controls:
    Left mouse drag  -> draw current label
    Right mouse drag -> erase to background
    1 -> leaf label
    2 -> disease label
    0 -> background / erase
    s -> save mask
    n -> save and next image
    b -> previous image
    q -> quit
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

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# ANNOTATOR
# ============================================================

class Annotator:

    def __init__(self, image_paths, output_dir, brush=12):

        self.images = image_paths
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.brush = brush

        self.index = 0
        self.label = 1

        self.image = None
        self.display = None
        self.mask = None

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    def load(self):

        path = self.images[self.index]

        self.image = cv2.imread(str(path))

        if self.image is None:
            raise ValueError(
                f"Cannot read image: {path}"
            )

        h, w = self.image.shape[:2]

        self.mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        # ----------------------------------------------------
        # Load existing mask if it already exists
        # ----------------------------------------------------

        saved_mask = (
            self.output_dir /
            f"{path.stem}.png"
        )

        if saved_mask.exists():

            old = cv2.imread(
                str(saved_mask),
                cv2.IMREAD_GRAYSCALE
            )

            if old is not None and old.shape == self.mask.shape:

                self.mask = old

                print(
                    f"Loaded existing mask: "
                    f"{saved_mask.name}"
                )

        self.render()

        print()
        print(
            f"[{self.index + 1}/{len(self.images)}] "
            f"{path.name}"
        )

        print(
            f"Current label: {self.label}"
        )

    # --------------------------------------------------------
    # DRAW DISPLAY
    # --------------------------------------------------------

    def render(self):

        self.display = self.image.copy()

        overlay = self.display.copy()

        # Leaf = orange
        overlay[self.mask == 1] = (
            255,
            180,
            0
        )

        # Disease = red
        overlay[self.mask == 2] = (
            0,
            0,
            255
        )

        self.display = cv2.addWeighted(
            self.display,
            0.65,
            overlay,
            0.35,
            0
        )

        # Instructions
        cv2.putText(
            self.display,
            (
                f"Label: {self.label} | "
                f"1=Leaf  2=Disease  0=Erase | "
                f"s=Save  n=Next  b=Back  q=Quit"
            ),
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

    # --------------------------------------------------------
    # PAINT
    # --------------------------------------------------------

    def paint(self, x, y, value):

        cv2.circle(
            self.mask,
            (x, y),
            self.brush,
            int(value),
            -1
        )

        self.render()

    # --------------------------------------------------------
    # MOUSE
    # --------------------------------------------------------

    def mouse(
        self,
        event,
        x,
        y,
        flags,
        param
    ):

        # Left mouse button
        if event == cv2.EVENT_LBUTTONDOWN:

            self.paint(
                x,
                y,
                self.label
            )

        # Right mouse button
        elif event == cv2.EVENT_RBUTTONDOWN:

            self.paint(
                x,
                y,
                0
            )

        # Left drag
        elif (
            event == cv2.EVENT_MOUSEMOVE
            and flags & cv2.EVENT_FLAG_LBUTTON
        ):

            self.paint(
                x,
                y,
                self.label
            )

        # Right drag
        elif (
            event == cv2.EVENT_MOUSEMOVE
            and flags & cv2.EVENT_FLAG_RBUTTON
        ):

            self.paint(
                x,
                y,
                0
            )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    def save(self):

        path = self.images[self.index]

        output_file = (
            self.output_dir /
            f"{path.stem}.png"
        )

        cv2.imwrite(
            str(output_file),
            self.mask
        )

        print(
            f"Saved mask: {output_file}"
        )

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    def run(self):

        cv2.namedWindow(
            "Annotator",
            cv2.WINDOW_NORMAL
        )

        cv2.setMouseCallback(
            "Annotator",
            self.mouse
        )

        self.load()

        while True:

            cv2.imshow(
                "Annotator",
                self.display
            )

            key = cv2.waitKey(20) & 0xFF

            # ----------------------------------------------
            # Label selection
            # ----------------------------------------------

            if key == ord("1"):

                self.label = 1
                self.render()

                print("Selected label: LEAF")

            elif key == ord("2"):

                self.label = 2
                self.render()

                print("Selected label: DISEASE")

            elif key == ord("0"):

                self.label = 0
                self.render()

                print("Selected label: ERASE")

            # ----------------------------------------------
            # Save
            # ----------------------------------------------

            elif key == ord("s"):

                self.save()

            # ----------------------------------------------
            # Next image
            # ----------------------------------------------

            elif key == ord("n"):

                self.save()

                self.index += 1

                if self.index >= len(self.images):

                    print()
                    print(
                        "All images in this folder "
                        "have been completed."
                    )

                    break

                self.load()

            # ----------------------------------------------
            # Previous image
            # ----------------------------------------------

            elif key == ord("b"):

                if self.index > 0:

                    self.index -= 1
                    self.load()

                else:

                    print(
                        "Already at the first image."
                    )

            # ----------------------------------------------
            # Quit
            # ----------------------------------------------

            elif key == ord("q"):

                print("Exiting annotation tool.")

                break

        cv2.destroyAllWindows()


# ============================================================
# GET IMAGES
# ============================================================

def get_images(folder):

    if not folder.exists():

        raise FileNotFoundError(
            f"Folder not found:\n{folder}"
        )

    images = sorted([
        p
        for p in folder.iterdir()
        if (
            p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
        )
    ])

    return images


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CITRUS DISEASE SEVERITY MASK ANNOTATOR")
    print("=" * 70)

    print()
    print("Dataset:", BASE_DIR.resolve())

    print()
    print("You will annotate:")
    print("  1 = Leaf")
    print("  2 = Disease")
    print("  0 = Erase")
    print()

    # --------------------------------------------------------
    # Process train / val / test separately
    # --------------------------------------------------------

    for split in ["train", "val", "test"]:

        image_dir = IMAGE_DIR / split
        mask_dir = MASK_DIR / split

        images = get_images(image_dir)

        if not images:

            print(
                f"\nNo images found in {image_dir}"
            )

            continue

        print()
        print("=" * 70)
        print(
            f"{split.upper()} SET"
        )
        print("=" * 70)

        print(
            f"Images found: {len(images)}"
        )

        print(
            f"Masks will be saved to:"
        )

        print(
            f"  {mask_dir.resolve()}"
        )

        print()
        print(
            "Press ENTER to start this split."
        )

        input()

        annotator = Annotator(
            images,
            mask_dir,
            brush=12
        )

        annotator.run()

        print()
        print(
            f"Finished {split} set."
        )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()