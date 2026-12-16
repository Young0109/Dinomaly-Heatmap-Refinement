"""Regression checks using the committed MVTec cache."""
import unittest

import torch

from refinement.pipeline import Project
from refinement.paths import MASK_METHODS


class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        cls.project = Project()

    def test_heldout_mask_and_area_only_methods(self):
        case = self.project.inspect("wood/test/hole/005.png")
        self.assertEqual(set(case["masks"]), set(MASK_METHODS))
        self.assertTrue(case["ground_truth"].any())
        self.assertFalse(case["masks"]["threshold_baseline"].any())
        self.assertTrue(case["masks"]["cnn_v2_heatmap_en0"].any())
        rows = case["heldout"]
        self.assertEqual(len(rows), 5)
        self.assertEqual(set(rows.loc[rows.dice.notna(), "method"]), set(MASK_METHODS))

    def test_train_sample_has_no_heldout_metrics(self):
        case = self.project.inspect("wood/test/scratch/000.png")
        self.assertEqual(case["split"], "train")
        self.assertEqual(case["ground_truth"].sum(), 19327)
        self.assertTrue(case["heldout"].empty)
        self.assertTrue(case["regions"].empty)

    def test_separate_protocols(self):
        project = self.project
        self.assertEqual(project.heldout.image_id.nunique(), 63)
        self.assertEqual(len(project.review), 311)
        self.assertTrue(project.review.index.is_unique)
        self.assertEqual(len(project.type_predictions()), 96)
        self.assertEqual(len(project.type_predictions("whole_image", heldout=False)), 237)
        with self.assertRaises(ValueError):
            project.type_predictions("cnn_v2_region", heldout=False)
        self.assertTrue(project.review.loc[project.review.label == "good", "score_type"].isna().all())
        self.assertTrue(project.heldout.loc[project.heldout.defect_category == "good", "dice"].isna().all())

    def test_unknown_sample(self):
        with self.assertRaises(KeyError):
            self.project.inspect("wood/test/good/999.png")


if __name__ == "__main__":
    unittest.main()
