"""Synthetic lightweight checks; no model downloads, torch, or webcam required."""
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import wastevision_taco_realwaste as w

class Smoke(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(w.clip_coco_box([-10, -5, 40, 30], 20, 20), (0, 0, 20, 20))
        self.assertIsNone(w.clip_coco_box([0, 0, -1, 5], 20, 20))
        self.assertAlmostEqual(w.iou((0, 0, 10, 10), (5, 0, 15, 10)), 1/3)
        self.assertEqual(w.letterbox(Image.new("RGB", (40, 80))).size, (224, 224))
        self.assertEqual(w.crop_box(Image.new("RGB", (100, 100)), (10, 10, 50, 50)).size, (44, 44))

    def test_prepare_and_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real = root / "RealWaste"
            taco = root / "TACO" / "data"
            taco.mkdir(parents=True)
            for i, material in enumerate(w.CLASSES):
                d = real / material
                d.mkdir(parents=True)
                for j in range(5):
                    arr = np.random.default_rng(i*100+j).integers(0, 256, (48, 52, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(d / f"{j}.png")
                (d / "duplicate.png").write_bytes((d / "0.png").read_bytes())
            images, anns = [], []
            cats = [{"id": 2, "name": "Clear plastic bottle"}, {"id": 4, "name": "Unlabeled litter"}]
            batch = taco / "batch_1"
            batch.mkdir()
            for i in range(12):
                name = f"batch_1/{i}.png"
                arr = np.random.default_rng(1000+i).integers(0, 256, (100, 120, 3), dtype=np.uint8)
                Image.fromarray(arr).save(taco / name)
                images.append({"id": i, "file_name": name, "width": 120, "height": 100})
                anns.extend([
                    {"id": 2*i, "image_id": i, "category_id": 2, "bbox": [10,10,30,40]},
                    {"id": 2*i+1, "image_id": i, "category_id": 4, "bbox": [80,10,20,40]},
                ])
            annotations = taco / "annotations.json"
            annotations.write_text(json.dumps(dict(images=images, annotations=anns, categories=cats)))
            work = root / "out"
            prepared = w.prepare_data(real, taco.parent, work)
            rows = w.read_csv(prepared / "classification.csv")
            counts = {s: len([r for r in rows if r["source"] == s]) for s in ("RealWaste", "TACO")}
            self.assertEqual(counts, {"RealWaste": 45, "TACO": 12})
            self.assertTrue(all(Path(prepared / r["path"]).is_file() for r in rows))
            seen = defaultdict(set)
            for row in rows:
                seen[row["group"]].add(row["split"])
            self.assertTrue(all(len(v) == 1 for v in seen.values()))
            for split in w.SPLITS:
                image_files = list((prepared / "yolo" / "images" / split).glob("*.jpg"))
                label_files = list((prepared / "yolo" / "labels" / split).glob("*.txt"))
                self.assertEqual(len(image_files), len(label_files))
                for file in label_files:
                    lines = file.read_text().splitlines()
                    self.assertEqual(len(lines), 2)
                    for line in lines:
                        cls, *coords = map(float, line.split())
                        self.assertEqual(cls, 0)
                        self.assertTrue(all(0 <= c <= 1 for c in coords))
            class MockVision:
                det_conf = .35
                cls_conf = .65
                def predict(self, image):
                    return [
                        {"box":[10,10,40,50], "detector_score": .9, "predicted_index": 6,
                         "material":"Plastic"},
                        {"box":[80,10,100,50], "detector_score": .8, "predicted_index": 6,
                         "material":"Plastic"},
                    ]
            metrics = w.evaluate_pipeline(MockVision(), work)
            self.assertEqual(metrics["detection_precision_at_threshold"], 1.0)
            self.assertEqual(metrics["end_to_end_material_recall"], 1.0)
            with self.assertRaises(FileExistsError):
                w.prepare_data(real, taco.parent, work)
            (batch / "0.png").unlink()
            with self.assertRaises(FileNotFoundError):
                w.prepare_data(real, taco.parent, root / "missing")

    def test_metrics(self):
        scores = w.classifier_scores([0, 0, 6, 6], [0, 6, 6, 6])
        self.assertEqual(scores["accuracy"], .75)
        self.assertEqual(scores["macro_classes"], ["Cardboard", "Plastic"])
        self.assertEqual(len(scores["confusion_matrix"]), 9)

if __name__ == "__main__":
    unittest.main(verbosity=2)
