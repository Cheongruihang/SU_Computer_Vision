# WasteVision — RealWaste + TACO + TU Wien

Full revision of the previous WasteVision project, with **no Roboflow downloads and no manually collected/labelled contamination dataset**. Python 3.10 or 3.11 recommended. Training defaults to 12 epochs.

## What changed?

The unavailable Multiple Waste dataset was replaced by the **TU Wien Image Dataset of Domestic Organic Waste and Non-Organic Contaminants for Classification and Segmentation**. The author's official labels are used directly:
- `images/organic/`: 119 images of pure organic waste (class 0).
- `images/non-organic/`: 324 images with non-organic contaminants mixed into organic waste (class 1).
- `images/background/`: 7 background-only photos, excluded from the binary classifier.
- `masks/`: supplied masks are not used by this binary classification implementation.

**Important change in scope:** This model detects whether a complete organic waste scene appears to contain non-organic items. It does NOT classify whether an individual plastic bottle, cardboard box, metal can or glass bottle is dirty, greasy, or covered with food waste. It does not localize contaminants or predict their specific material identity. YOLO and the material classifier provide separate per-object predictions. The contamination prediction is at the scene level, not attached to object boxes. PackWISE and RealWaste lack dedicated binary surface-contamination labels, so automatically treating them as clean or dirty would be invalid. No generated labels or pseudo-labels are used here.

The full system has two branches:
1. TACO → one-class YOLOv8n detects waste anywhere in the image → RealWaste + mapped TACO crops → MobileNetV2 predicts one of nine material categories (GrabCut optional; CNN baseline also available).
2. TU Wien → separate MobileNetV2 binary classifier processes the entire unsegmented organic waste scene.

## Step 1 — Download datasets from their original sources

| Dataset | Purpose | Link |
| --- | --- | --- |
| RealWaste | 9-class waste material classifier | https://archive.ics.uci.edu/dataset/908/realwaste |
| TACO | Waste object localization and supporting material crop labels | https://github.com/pedropro/TACO |
| TU Wien organic waste contamination | 443 labelled waste scenes from 450 total photos | https://researchdata.tuwien.at/records/27k90-dvw73 |

The TU Wien archive is approximately **5.1 GiB**. The official filename is `TUW_2024-SmartTrashCan_Organic_Waste_Dataset.zip`; the published MD5 is `a7bbbd61e899ede1123caa064d41fb89`.
You can provide the archive directly to the program; it reads images only and does not extract the full ZIP. It also accepts an already-extracted directory. Download the complete archive and review the provider's usage terms.

Suggested structure (adapt paths to the actual locations of your datasets):

```text
WasteVision/
  wastevision_tuw.py
  WasteVision_TUW.ipynb
  requirements.txt
  datasets/
    RealWaste/
      Cardboard/
      Food Organics/
      Glass/
      Metal/
      Miscellaneous Trash/
      Paper/
      Plastic/
      Textile Trash/
      Vegetation/
    TACO/
      data/
        annotations.json
        batch_1/
        batch_2/
        ...
    TUW_2024-SmartTrashCan_Organic_Waste_Dataset.zip
  runs/
    wastevision/
```

If you already have the RealWaste and TACO datasets, reuse them. If TACO contains only an annotations file, complete the official download of images first. The script detects common nested dataset layouts or accepts `--taco-json` and `--taco-images` overrides.

## Step 2 — Install dependencies (Windows PowerShell)

Open a PowerShell terminal in the extracted project directory. Use local Windows Python for webcam access, not Colab or WSL.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install jupyter ipykernel
```

If Python 3.10 is installed instead, change `py -3.11` to `py -3.10`. If already using a configured Python environment, install `requirements.txt` there instead. Commands below assume `python` refers to that environment. Otherwise replace it with `.\.venv\Scripts\python.exe`.

For NVIDIA GPU setup, use the compatible torch + torchvision build from https://pytorch.org/get-started/locally/ . Check `python -c "import torch; print(torch.cuda.is_available())"`. Default device is auto (NVIDIA CUDA when available, otherwise CPU). Use `--device cpu` if needed. The first training run downloads YOLO and ImageNet pretrained weights over the internet.

## Step 3 — Prepare and train the first two existing models (skip if already trained)

Use the same work directory as your previous project, or supply `--work-dir` on every command to select a different one.

```powershell
python wastevision_tuw.py prepare --realwaste "datasets/RealWaste" --taco "datasets/TACO"
python wastevision_tuw.py train-yolo --epochs 12
python wastevision_tuw.py train-classifiers --model mobilenetv2 --epochs 12
```

Optional CNN baseline for coursework:
```powershell
python wastevision_tuw.py train-classifiers --model cnn --epochs 12
```

Optional GrabCut material classifier:
```powershell
python wastevision_tuw.py train-classifiers --model mobilenetv2 --epochs 12 --grabcut
```

Existing compatible detector and material checkpoints can be reused:
- `runs/wastevision/models/yolo_waste.pt`
- `runs/wastevision/models/mobilenetv2_combined_raw.pt`
- Or the GrabCut checkpoint `runs/wastevision/models/mobilenetv2_combined_grabcut.pt` (specify this on inference commands using `--classifier`).
Reuse the old `runs/wastevision/prepared` folder for evaluation if you trained from it; preparing twice is intentionally rejected.

## Step 4 — Prepare TU Wien automatically

Do not create clean/contaminated folders yourself. Use labels already in the downloaded release. If your archive has a different filename, adjust the path.

```powershell
python wastevision_tuw.py prepare-contamination --tuw "datasets/TUW_2024-SmartTrashCan_Organic_Waste_Dataset.zip"
```

Alternatively, pass an extracted folder:
```powershell
python wastevision_tuw.py prepare-contamination --tuw "datasets/TUW"
```

This imports the RGB scene labels, ignores masks/background, converts large image files into smaller JPEGs for training, removes exact pixel duplicates, groups visually similar frames by dHash, and targets a 70% train / 15% validation / 15% test split by groups. Every split must contain both labels. Actual split counts may differ from target due to groups. Review `runs/wastevision/tuw_contamination_prepared/summary.json` for counts. A warning is shown if the original release counts do not match. If the archive is incomplete, download the full file. If grouping makes a valid split impossible, a smaller `--hash-distance 0` can be tried, but this weakens near-duplicate protection and must be disclosed.

The dataset comes from a single household's organic-waste camera. Perceptual hashing reduces some leakage but cannot guarantee all scenes are independent, especially without collection-session IDs. Do not interpret the test split as proof of generalization to other households or webcam environments.

## Step 5 — Train the automatic contamination classifier

```powershell
python wastevision_tuw.py train-contamination --epochs 12
python wastevision_tuw.py eval-contamination
```

The best validation checkpoint is `runs/wastevision/models/tuw_contamination_mobilenetv2.pt`. It has a different filename and scope from the previous surface-contamination checkpoint. Do not reuse the previous binary contamination model. Class weights help account for the class imbalance. The training and validation metrics/loss curves, held-out accuracy, macro F1, class-specific precision/recall/F1, confusion matrix, and rejection/coverage metrics are generated from actual predictions.

## Step 6 — Test both inference modes

**Organic-waste contamination mode** (default integration). Use a view of an organic waste bin: aim the camera at waste contents rather than showing an isolated recyclable object. The detector and per-object material classifier work independently. The scene banner gives the contamination prediction for the entire frame. If no objects are detected, it abstains; test the standalone scene classifier to diagnose detector misses.

```powershell
python wastevision_tuw.py image --source "organic_bin.jpg" --output "results/organic_bin.jpg" --show
python wastevision_tuw.py webcam --camera 0
```

**General material classification (no bin contamination prediction)**:
```powershell
python wastevision_tuw.py image --source "bottle.jpg" --material-only --show
python wastevision_tuw.py webcam --camera 0 --material-only
```

**Standalone TU Wien scene classifier** (requires only contamination weights; the photo MUST show non-empty organic waste):
```powershell
python wastevision_tuw.py classify-contamination --source "organic_bin.jpg"
```

**Using the material GrabCut checkpoint**:
```powershell
python wastevision_tuw.py webcam --camera 0 --classifier "runs/wastevision/models/mobilenetv2_combined_grabcut.pt"
```

If `--camera 0` fails, try `--camera 1` or `--camera 2`, enable camera permissions and close other video-call apps. Press Q/Esc to exit and S to save an annotated frame and JSON predictions. The `image` command saves results and JSON as well.

Example JSON schema (illustrative, not a real measured result):
```json
{
  "objects": [
    {"material": "Plastic", "box": [20, 30, 150, 180], "classification_score": 0.84}
  ],
  "organic_bin": {
    "scope": "tuw_organic_bin_scene_v1",
    "contamination": "Non-organic contaminants detected",
    "contamination_score": 0.9
  }
}
```

The predicted material of an object and the binary scene-level result are separate predictions; even strong probabilities do not establish a material is dirty. Use `--material-only` for individual waste items or arbitrary non-organic scenes. Low confidence yields `Uncertain`; softmax confidence is not calibrated or a guarantee. Blank views are not part of the binary training dataset.

## Step 7 — Evaluate and record your own results

```powershell
python wastevision_tuw.py eval-yolo
python wastevision_tuw.py eval-classifiers
python wastevision_tuw.py eval-pipeline
python wastevision_tuw.py eval-contamination
```

YOLO precision/recall/mAP and material classification metrics use held-out TACO/RealWaste data. TU Wien scene contamination uses its own held-out subset. TACO pipeline metrics do not measure contamination and cannot be presented as end-to-end contamination accuracy. For an actual webcam demo, use example clean and mixed organic bin scenes and note the domain difference.

## Jupyter Notebook

Open the notebook using `python -m jupyter notebook` from the project folder. Run implementation cells, configure the root paths, then enable and run only the desired workflow blocks. Set the appropriate Boolean flag to True in each step.

## Validation and limitations

This revision was syntax-checked; nine synthetic data preparation and logic unit tests passed. Run `python -m unittest test_wastevision -v` to reproduce them. The official multi-GB dataset archive was not downloaded or exercised; full PyTorch/YOLO training, true dataset metrics and webcam inference were not tested in the creation environment. No dataset or model weight is bundled. The project uses official label semantics without manually labelling images.

## Dataset references

1. Single, S., Iranmanesh, S., and Raad, R. (2023). RealWaste. UCI ML Repository. https://doi.org/10.24432/C5SS4G
2. Proença, P. F. and Simões, P. (2020). TACO: Trash Annotations in Context for Litter Detection. https://github.com/pedropro/TACO
3. Wolling, F. and Pal, G. (2024). Image Dataset of Domestic Organic Waste and Non-Organic Contaminants for Classification and Segmentation. TU Wien Research Data. https://doi.org/10.48436/27k90-dvw73
