# WasteVision — TACO + RealWaste + YOLOv8n

## 1. Download the datasets

- [Original RealWaste dataset (UCI)](https://archive.ics.uci.edu/dataset/908/realwaste).
  Download and extract the ZIP. The script finds the folder containing the nine
  official class subdirectories, including a nested RealWaste folder.
- [Original TACO repository](https://github.com/pedropro/TACO).
  Obtain its official data/annotations.json and corresponding image files.
  Follow its README to run python download.py, or use the repository's linked
  [Zenodo archive](https://doi.org/10.5281/zenodo.3587843). Use the official
  reviewed annotations.json, not annotations_unofficial.json. Some hosted
  images may be unavailable; prefer the complete archive. If you knowingly
  proceed with a partial dataset, --allow-missing-taco logs exclusions.
- Datasets and weights are not redistributed. Training first downloads pretrained
  weights unless local weights are available. Internet access is needed for
  official weight downloads.

Recommended folder layout:

    WasteVision/
      wastevision_taco_realwaste.py
      WasteVision_TACO_RealWaste_YOLO.ipynb
      requirements.txt
      test_smoke.py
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
              000001.jpg
            batch_2/
            ...
      test_images/
        bottle.jpg

TACO image filenames are resolved relative to the annotation folder and given
root. Use --taco-json and --taco-images (directory containing batch folders)
if your layout differs.

See TACO_GROUPS in the code for explicit category mappings. Ambiguous materials,
unlabeled litter, tiny/crowd instances and unsupported categories remain positive
detection examples but are not used for classification labels. TACO does not
provide equal support for all nine materials. Inspect mapped crops and the
dataset_summary.json report before training.

## 2. Installation on Windows PowerShell

Python 3.10 or 3.11 is recommended. In the extracted project folder:

    py -3.10 -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

If activation is blocked, use .venv\Scripts\python.exe directly.
For GPU acceleration, install matching torch and torchvision CUDA builds
using the [official PyTorch selector](https://pytorch.org/get-started/locally/).
Then check:

    python -c "import torch, torchvision, cv2, ultralytics; print(torch.__version__, torch.cuda.is_available())"

For macOS/Linux: python3 -m venv .venv, then source .venv/bin/activate, followed
by the same pip commands. The default device is CUDA if available, otherwise CPU.
You can specify --device cpu or --device mps. CPU training can be slow.
Do not install opencv-python-headless for webcam windows. Use a Python process
running on your actual computer, not an online or remote notebook.

## 3. Run the full pipeline

### A. Prepare the datasets

    python wastevision_taco_realwaste.py prepare --realwaste "datasets/RealWaste" --taco "datasets/TACO"

The script uses approximately 70/15/15 train/val/test partitions. It removes exact
byte duplicates, stratifies RealWaste by material and splits TACO by image before
cropping, preventing crops of the same original from crossing partitions.
It validates and clips COCO boxes, normalizes coordinates to YOLO labels, checks
EXIF image orientation against annotation dimensions, and saves orientation-fixed
JPEGs up to 1280 px. It does not invent bounding boxes for RealWaste. Near
duplicates or repeated physical objects may still cross sets; manually group
such cases before splitting for a rigorous study. Keep raw RealWaste paths
unchanged: the manifest references absolute paths. If you move the project,
prepare again in a fresh work directory.

An existing prepared folder is not overwritten. Use a new --work-dir for a new
split, and use the same --work-dir in all subsequent commands.

### B. Train YOLOv8n on TACO

    python wastevision_taco_realwaste.py train-yolo --epochs 12 --batch 8

Fine-tunes official pretrained YOLO weights on a single waste detection class.
Best checkpoint: runs/wastevision/models/yolo_waste.pt.

### C. Train CNN and MobileNetV2

    python wastevision_taco_realwaste.py train-classifiers --epochs 12 --batch 32 --model both

Both use 224x224 RGB letterboxing, consistent ImageNet normalization, class-weighted
cross-entropy, train-only augmentation and validation checkpoint selection.
CNN starts from scratch; MobileNetV2 initially freezes ImageNet features and
fine-tunes the final four blocks after warm-up. If offline without cached ImageNet
weights, --no-pretrained enables training from scratch, which is not equivalent
to transfer learning.

For a report comparison train RealWaste-only models and optional GrabCut:

    python wastevision_taco_realwaste.py train-classifiers --model both --data-source realwaste --epochs 12
    python wastevision_taco_realwaste.py train-classifiers --model mobilenetv2 --grabcut --epochs 12

GrabCut defaults to OFF; if selected, it is applied consistently at training and
inference with fallback if segmentation fails. Model checkpoints with different
data sources and segmentation choices have distinct names. Re-running the same
configuration replaces its classifier checkpoint/history; archive old results
first if needed.

### D. Evaluate the models

    python wastevision_taco_realwaste.py eval-yolo
    python wastevision_taco_realwaste.py eval-classifiers
    python wastevision_taco_realwaste.py eval-pipeline

### E. Test a saved image

    python wastevision_taco_realwaste.py image --source "test_images/bottle.jpg" --output "prediction.jpg"

Classifier-only diagnostic (single-object, tightly cropped photo):

    python wastevision_taco_realwaste.py classify-image --source "test_images/bottle.jpg"

Choose CNN as the classifier:

    python wastevision_taco_realwaste.py image --source "test_images/bottle.jpg" --classifier "runs/wastevision/models/cnn_combined_raw.pt"

### F. Automatic webcam detection

    python wastevision_taco_realwaste.py webcam --camera 0

Detection boxes follow waste objects without placing them in a fixed area.
Each object shows its material prediction, classifier/detector confidence, and
approximate processed FPS. Press Q/Esc to quit or S to save a frame and its
prediction JSON.

For camera index errors try:

    python wastevision_taco_realwaste.py webcam --camera 1 --device cpu

For your earlier nb_devices=0/camera index out of range error: run locally,
grant camera access to Python/Jupyter, close Zoom/Teams/other camera apps,
try alternate camera indexes, then test a snapshot with the image command.
Cloud notebooks and WSL without camera passthrough generally cannot open
your local webcam with VideoCapture.

Defaults: --det-conf 0.35, --cls-conf 0.65. Predictions below the classifier
threshold appear as Uncertain; no detections return no boxes. Softmax confidence
does not guarantee correctness. Validate thresholds on indoor examples.
For faster CPU inference use --imgsz 416, but evaluate the accuracy tradeoff.



## Output folders

    runs/wastevision/
      prepared/
        classification.csv
        taco_ground_truth.csv
        dataset_summary.json
        taco.yaml
        yolo/images/{train,val,test}/
        yolo/labels/{train,val,test}/
        crops/{train,val,test}/
      models/
        yolo_waste.pt
        cnn_combined_raw.pt
        mobilenetv2_combined_raw.pt
        *.history.csv / *.history.png
      yolo_runs/
      evaluation/
        yolo_metrics.json
        *_metrics.json
        *_cm.png
        pipeline_metrics.json

