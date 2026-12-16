"""Integration tests for the optional local inspection UI."""
from io import BytesIO
import json
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

try:
    import dashboard as gui
except ModuleNotFoundError as exc:
    if exc.name != "fastapi":
        raise
    raise unittest.SkipTest("Install requirements-gui.txt for dashboard tests") from exc


class DashboardTests(unittest.TestCase):
    def test_archived_cases(self):
        for image_id, group in gui.project.heldout.groupby("image_id"):
            i = gui.ids.index(image_id)
            rows = group.set_index("method")
            for model, method in gui.methods.items():
                data, mask = gui.measure(i, model, None)
                self.assertAlmostEqual(data["area"], rows.at[method, "pred_area_pct"])
                self.assertEqual(data["pixels"], int(mask.sum()))
                self.assertEqual(data["pixels"], sum(r["pixels"] for r in data["regions"]))

    def test_threshold_is_temporary(self):
        i = gui.ids.index("metal_nut/test/scratch/013.png")
        self.assertEqual(gui.measure(i, "v2", 1)[0]["pixels"], 0)
        self.assertEqual(gui.measure(i, "v2", None)[0]["pixels"], 8282)
        self.assertIsNone(gui.measure(gui.ids.index("wood/test/good/006.png"), "v2", None)[0]["dice"])

    def test_export_contents(self):
        i = gui.ids.index("wood/test/color/001.png")
        with ZipFile(BytesIO(gui.export(i, "baseline", None).body)) as bundle:
            details = json.loads(bundle.read("inspection.json"))
            self.assertEqual(details["image_id"], gui.ids[i])
            with Image.open(BytesIO(bundle.read("mask.png"))) as mask:
                self.assertEqual(mask.size, (392, 392))
                self.assertEqual(np.count_nonzero(mask), details["pixels"])
            self.assertIn("regions.csv", bundle.namelist())

    def test_review_order_and_scope(self):
        rows = gui.review()
        self.assertEqual(gui.ids, [r["image_id"] for r in rows])
        rows.sort(key=lambda r: r["score_combined"])
        self.assertAlmostEqual(np.mean([r["pass"] for r in rows[93:]]), 0.80733944954)
        self.assertEqual(len(gui.catalog()["types"]), 96)

    def test_invalid_sample(self):
        with self.assertRaises(gui.HTTPException):
            gui.sample(-1)
