"""Smoke tests (synthetic files only; no PyTorch, camera, or datasets required)."""
import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from PIL import Image
import numpy as np
from wastevision_tuw import (
    CLASSES, CONTAMINATION_CLASSES, CONTAMINATION_SCOPE, prepare_data,
    prepare_contamination, contamination_rows, assign_near_duplicate_groups,
    ContaminationClassifier, WasteVisionContamination, infer_frame, parser, read_csv,
    contamination_checkpoint, tuw_category
)


class TestWasteVisionTUW(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rng = np.random.default_rng(42)

    def tearDown(self):
        self.temp.cleanup()

    def image(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(self.rng.integers(0,256,(80,80,3),dtype=np.uint8))
        image.save(path)

    def tuw_folder(self):
        root = self.root / "TUW"
        for label in ("organic","non-organic"):
            for n in range(10):
                self.image(root/"images"/label/f"sample_{n}.png")
        self.image(root/"images"/"background"/"background.png")
        self.image(root/"masks"/"organic"/"ignored.png")
        # exact duplicate must not become another independent training/test example
        p=root/"images"/"organic"
        (p/"duplicate.png").write_bytes((p/"sample_0.png").read_bytes())
        return root

    def check_tuw_preparation(self, work, prepared):
        data = json.loads((prepared/"summary.json").read_text())
        self.assertEqual(data["scope"], CONTAMINATION_SCOPE)
        self.assertEqual(data["background_images_excluded"],1)
        self.assertEqual(data["exact_duplicate_images_excluded"],1)
        groups = {}
        total = 0
        for split in ("train","val","test"):
            rows = contamination_rows(work,split)
            self.assertEqual({int(r["label"]) for r in rows},{0,1})
            total += len(rows)
            for r in rows:
                self.assertEqual(groups.setdefault(r["group"],split),split)
                self.assertTrue((prepared/r["path"]).is_file())
                self.assertNotIn("/masks/",r["original_path"])
        self.assertEqual(total,20)

    def test_labelled_folder(self):
        work=self.root/"runs"
        source=self.tuw_folder()
        with contextlib.redirect_stdout(io.StringIO()):
            prepared=prepare_contamination(work,source)
        self.check_tuw_preparation(work,prepared)

    def test_zip_no_extraction(self):
        source=self.tuw_folder()
        archive=self.root/"official.zip"
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
            for p in sorted(source.rglob("*.png")):
                z.write(p, "nested/"+p.relative_to(source).as_posix())
        work=self.root/"zipruns"
        with contextlib.redirect_stdout(io.StringIO()):
            prepared=prepare_contamination(work,archive)
        self.check_tuw_preparation(work,prepared)

    def test_missing_class(self):
        source=self.root/"bad"
        self.image(source/"images"/"organic"/"photo.png")
        with self.assertRaises(ValueError):
            prepare_contamination(self.root/"runs",source)
        self.assertFalse((self.root/"runs"/"tuw_contamination_prepared").exists())

    def test_conflicting_labels(self):
        source=self.tuw_folder()
        p=source/"images"/"non-organic"/"conflict.png"
        p.write_bytes((source/"images"/"organic"/"sample_0.png").read_bytes())
        with self.assertRaisesRegex(ValueError,"conflicting"):
            prepare_contamination(self.root/"runs",source)

    def test_near_duplicate_grouping(self):
        rows=[dict(phash=0,label=0),dict(phash=1,label=1),dict(phash=2**63-1,label=1)]
        result=assign_near_duplicate_groups(rows,3)
        self.assertEqual(result[0]["group"],result[1]["group"])
        self.assertNotEqual(result[0]["group"],result[2]["group"])

    def test_label_paths(self):
        self.assertEqual(tuw_category("root/images/non-organic/image.png"),"non-organic")
        self.assertIsNone(tuw_category("root/masks/organic/image.png"))

    def test_scene_inference(self):
        c=ContaminationClassifier.__new__(ContaminationClassifier)
        c.threshold=.65
        self.assertEqual(c.interpret([.8,.2])["contamination"],CONTAMINATION_CLASSES[0])
        self.assertEqual(c.interpret([.1,.9])["contamination"],CONTAMINATION_CLASSES[1])
        self.assertEqual(c.interpret([.55,.45])["contamination"],"Uncertain")
        class Stub:
            def predict_images(self, images):
                return [c.interpret([.1,.9])]
        vision=WasteVisionContamination.__new__(WasteVisionContamination)
        vision.contamination_model=Stub()
        vision.predict=lambda image:[{"material":"Plastic", "box":[0,0,10,10]}]
        scene=infer_frame(vision,Image.new("RGB",(20,20)))
        self.assertEqual(scene["organic_bin"]["contamination"],CONTAMINATION_CLASSES[1])
        self.assertNotIn("contamination",scene["objects"][0])
        vision.predict=lambda image:[]
        self.assertEqual(infer_frame(vision,Image.new("RGB",(20,20)))["organic_bin"]["contamination"],"No waste detected")

    def test_original_material_preparation(self):
        rw=self.root/"RealWaste"
        for name in CLASSES:
            for n in range(3):
                self.image(rw/name/f"photo{n}.png")
        taco=self.root/"TACO"
        annotations={"images":[],"annotations":[],"categories":[{"id":1,"name":"Clear plastic bottle"}]}
        for n in range(3):
            self.image(taco/f"item{n}.png")
            annotations["images"].append(dict(id=n,file_name=f"item{n}.png",width=80,height=80))
            annotations["annotations"].append(dict(id=n,image_id=n,category_id=1,bbox=[15,15,40,40]))
        (taco/"annotations.json").write_text(json.dumps(annotations))
        with contextlib.redirect_stdout(io.StringIO()):
            out=prepare_data(rw,taco,self.root/"runs")
        self.assertEqual(len(read_csv(out/"classification.csv")),30)

    def test_cli(self):
        self.assertEqual(parser().parse_args(["prepare-contamination","--tuw","data.zip"]).tuw,"data.zip")
        self.assertEqual(parser().parse_args(["train-contamination"]).epochs,12)
        self.assertEqual(parser().parse_args(["webcam"]).camera,0)
        self.assertTrue(parser().parse_args(["webcam","--material-only"]).material_only)
        self.assertEqual(contamination_checkpoint("runs").name,"tuw_contamination_mobilenetv2.pt")


if __name__=="__main__":
    unittest.main()
