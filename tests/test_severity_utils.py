import unittest

import cv2
import numpy as np

from severity_utils import severity_from_mask
from opencv_severity import (
    OpenCVSeverityConfig,
    SeverityThresholds,
    estimate_severity,
)


class SeverityFromMaskTests(unittest.TestCase):
    def test_background_is_excluded_and_disease_is_in_denominator(self):
        percentage, category = severity_from_mask(
            np.array([0, 0, 1, 2], dtype=np.uint8)
        )

        self.assertEqual(percentage, 50.0)
        self.assertEqual(category, "Moderate")

    def test_disease_only_pixels_are_leaf_pixels(self):
        percentage, category = severity_from_mask(
            np.array([0, 2, 2], dtype=np.uint8)
        )

        self.assertEqual(percentage, 100.0)
        self.assertEqual(category, "Severe")

    def test_severity_thresholds(self):
        cases = [
            (0, "Healthy"),
            (25, "Mild"),
            (26, "Moderate"),
            (50, "Moderate"),
            (51, "Severe"),
        ]

        for disease_count, expected_category in cases:
            with self.subTest(disease_count=disease_count):
                mask = np.array(
                    [1] * (100 - disease_count) + [2] * disease_count,
                    dtype=np.uint8,
                )
                percentage, category = severity_from_mask(mask)

                self.assertEqual(percentage, float(disease_count))
                self.assertEqual(category, expected_category)

    def test_empty_leaf_mask_is_unknown(self):
        percentage, category = severity_from_mask(
            np.zeros((4, 4), dtype=np.uint8)
        )

        self.assertEqual(percentage, 0.0)
        self.assertEqual(category, "Unknown")


class OpenCVSeverityTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((256, 256, 3), 235, dtype=np.uint8)
        cv2.ellipse(self.image, (128, 128), (76, 104), 18, 0, 360, (48, 135, 42), -1)
        cv2.ellipse(self.image, (104, 135), (18, 24), 0, 0, 360, (105, 65, 42), -1)

    def test_masks_are_binary_and_disease_is_inside_leaf(self):
        result = estimate_severity(self.image, "Anthracnose")

        self.assertGreater(result["total_leaf_area"], 0)
        self.assertGreater(result["estimated_diseased_area"], 0)
        self.assertLessEqual(
            result["estimated_diseased_area"],
            result["total_leaf_area"],
        )
        self.assertTrue(
            np.all(result["disease_mask"][result["leaf_mask"] == 0] == 0)
        )
        self.assertTrue(set(np.unique(result["leaf_mask"])).issubset({0, 255}))

    def test_healthy_class_is_zero_with_healthy_grade(self):
        result = estimate_severity(self.image, "Healthy Lemon Leaf")

        self.assertEqual(result["severity_percentage"], 0.0)
        self.assertEqual(result["severity_grade"], "Healthy")
        self.assertEqual(result["estimated_diseased_area"], 0)

    def test_no_lesion_for_diseased_class_is_not_reported_as_zero(self):
        image = np.full((256, 256, 3), 235, dtype=np.uint8)
        cv2.ellipse(image, (128, 128), (76, 104), 18, 0, 360, (48, 135, 42), -1)

        result = estimate_severity(image, "Black_Spot")

        self.assertIsNone(result["severity_percentage"])
        self.assertEqual(result["severity_grade"], "Unknown")
        self.assertEqual(result["status"], "low_confidence")

    def test_thresholds_can_be_configured(self):
        config = OpenCVSeverityConfig(
            thresholds=SeverityThresholds(mild_max=0, moderate_max=0)
        )

        result = estimate_severity(
            self.image,
            "Anthracnose",
            config=config,
        )

        self.assertEqual(result["severity_grade"], "Severe")


if __name__ == "__main__":
    unittest.main()