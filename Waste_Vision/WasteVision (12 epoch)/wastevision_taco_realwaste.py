"""WasteVision: TACO YOLOv8n + RealWaste/TACO CNN and MobileNetV2.

Use Python 3.10/3.11. See README.md for dataset downloads and commands.
All image classification labels follow the original RealWaste nine-class order.
No contamination labels are inferred from material names or detector scores.
"""
from __future__ import annotations

# %% 1. Imports and configuration
import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SEED = 42
SIZE = 224
EPOCHS = 12
CLASSES = ("Cardboard", "Food Organics", "Glass", "Metal",
           "Miscellaneous Trash", "Paper", "Plastic", "Textile Trash", "Vegetation")
SPLITS = ("train", "val", "test")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# Deliberately conservative, exact TACO category -> RealWaste material mappings.
# Unmapped categories are still positive "waste" detection examples, NOT
# automatically assigned to Miscellaneous Trash (which is a real material class).
TACO_GROUPS = {
    "Cardboard": ["Corrugated carton", "Pizza box", "Toilet tube",
                  "Cardboard cigarette pack"],
    "Food Organics": ["Food waste"],
    "Glass": ["Glass bottle", "Glass jar", "Glass cup", "Broken glass"],
    "Metal": ["Drink can", "Food Can", "Pop tab", "Metal bottle cap", "Metal lid",
              "Scrap metal", "Aluminium foil"],
    "Paper": ["Normal paper", "Magazine paper", "Magazine", "Paper bag",
              "Paper straw", "Wrapping paper", "Tissues", "Tissue"],
    "Plastic": ["Clear plastic bottle", "Other plastic bottle", "Plastic bottle cap",
                "Plastic film", "Plastic straw", "Plastic lid", "Disposable plastic cup",
                "Other plastic cup", "Other plastic container", "Plastic utensils",
                "Plastic glooves", "Plastic gloves", "Plastic tube", "Styrofoam piece",
                "Foam cup", "Foam food container", "Single-use carrier bag",
                "Garbage bag", "Six pack rings", "Polypropylene bag", "Tupperware"],
}
TACO_MAP = {name.casefold(): CLASSES.index(material)
            for material, names in TACO_GROUPS.items() for name in names}

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")

def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def is_image(path):
    return path.is_file() and path.suffix.lower() in IMAGE_EXT

def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")

def split_items(items, rng):
    """Use disjoint, reproducible 70/15/15 splits of independent units."""
    items = list(items)
    if len(items) < 3:
        raise ValueError("Need >=3 distinct samples/groups to make train/val/test splits.")
    rng.shuffle(items)
    n_train = max(1, min(len(items)-2, round(len(items)*.70)))
    n_val = max(1, min(len(items)-n_train-1, round(len(items)*.15)))
    return dict(zip(SPLITS, (items[:n_train], items[n_train:n_train+n_val],
                           items[n_train+n_val:])))

def material_key(name):
    return " ".join(name.replace("_", " ").replace("-", " ").casefold().split())

def find_realwaste(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"RealWaste folder not found: {root}")
    target = [material_key(c) for c in CLASSES]
    for candidate in [root, *sorted(p for p in root.rglob("*") if p.is_dir()
                                   and p.name.casefold() == "realwaste")]:
        dirs = {material_key(p.name): p for p in candidate.iterdir() if p.is_dir()}
        if all(c in dirs for c in target):
            return {name: dirs[key] for name, key in zip(CLASSES, target)}
    raise ValueError(f"Cannot find a folder containing all nine RealWaste classes under {root}.")

def resolve_taco_json(root, explicit=None):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    root = Path(root).expanduser().resolve()
    for path in (root / "annotations.json", root / "data" / "annotations.json"):
        if path.is_file():
            return path
    matches = list(root.rglob("annotations.json"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError("Cannot uniquely find TACO's official annotations.json; use --taco-json.")

def taco_image_path(file_name, roots):
    # COCO file_name normally looks like batch_1/000001.jpg.
    # Ignore absolute paths and refuse paths escaping the supplied image root.
    rel = Path(str(file_name).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        return None
    for root in roots:
        for path in (root / rel, root / "data" / rel):
            if path.is_file():
                return path
    return None

def annotation_rgb(path, width, height):
    """Check EXIF orientation against the official annotation dimensions."""
    with Image.open(path) as raw:
        corrected = ImageOps.exif_transpose(raw)
        if corrected.size == (width, height):
            return corrected.convert("RGB")
        if raw.size == (width, height):
            return raw.convert("RGB")
    raise ValueError(f"Image size does not match annotation: {path} ({width}x{height})")

def clip_coco_box(bbox, width, height):
    try:
        x, y, w, h = (float(v) for v in bbox)
    except (ValueError, TypeError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    x1, y1 = max(0., x), max(0., y)
    x2, y2 = min(float(width), x+w), min(float(height), y+h)
    if x2-x1 < 2 or y2-y1 < 2:
        return None
    return x1, y1, x2, y2

def crop_box(image, box, pad=.05):
    """Same 5% context padding is used in training and prediction."""
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    left = max(0, math.floor(x1-pad*w))
    top = max(0, math.floor(y1-pad*h))
    right = min(image.width, math.ceil(x2+pad*w))
    bottom = min(image.height, math.ceil(y2+pad*h))
    if left >= right or top >= bottom:
        raise ValueError("Invalid crop")
    return image.crop((left, top, right, bottom))

# %% 2. Dataset preparation
def prepare_data(realwaste, taco, work_dir="runs/wastevision", taco_json=None,
                 taco_images=None, seed=SEED, allow_missing_taco=False):
    """Create manifests, a one-class YOLO dataset, and TACO classification crops.
    Split before cropping; keep all crops of each TACO image in one partition.
    An existing prepared folder is not overwritten.
    """
    work = Path(work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    final = work / "prepared"
    if final.exists():
        raise FileExistsError(f"{final} already exists. Use another --work-dir or move old data.")
    real_dirs = find_realwaste(realwaste)
    json_path = resolve_taco_json(taco, taco_json)
    roots = [Path(taco_images).expanduser().resolve()] if taco_images else []
    roots += [json_path.parent, Path(taco).expanduser().resolve()]
    data = json.loads(json_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    classification, detection_gt, warnings = [], [], []
    real_hashes = {}
    source_hashes = set()
    taco_mapping_counts = Counter()
    missing = []
    print("Preparing RealWaste (image-level classification labels)...", flush=True)
    for idx, name in enumerate(CLASSES):
        unique = {}
        for path in sorted(p for p in real_dirs[name].rglob("*") if is_image(p)):
            try:
                with Image.open(path) as im:
                    im.verify()
                digest = hash_file(path)
            except (OSError, ValueError) as exc:
                warnings.append(f"Unreadable RealWaste image skipped: {path} ({exc})")
                continue
            if digest in real_hashes and real_hashes[digest] != idx:
                raise ValueError(f"Duplicate image with conflicting RealWaste labels: {path}")
            real_hashes[digest] = idx
            unique.setdefault(digest, path.resolve())
        # Split de-duplicated unique images, stratified by material.
        for split, rows in split_items(sorted(unique.items()), rng).items():
            for digest, path in rows:
                source_hashes.add(digest)
                classification.append(dict(path=str(path), label=idx, material=name,
                                           source="RealWaste", split=split,
                                           group=f"rw:{digest}"))

    categories = {c["id"]: c["name"] for c in data["categories"]}
    annotations = defaultdict(list)
    for ann in data["annotations"]:
        annotations[ann["image_id"]].append(ann)
    candidates = []
    taco_seen = set()
    for info in sorted(data["images"], key=lambda v: v["id"]):
        path = taco_image_path(info["file_name"], roots)
        if path is None:
            missing.append(info["file_name"])
            continue
        try:
            digest = hash_file(path)
            width, height = int(info["width"]), int(info["height"])
            image = annotation_rgb(path, width, height)
            image.close()
        except (OSError, ValueError) as exc:
            missing.append(f"{path}: {exc}")
            continue
        if digest in source_hashes or digest in taco_seen:
            warnings.append(f"Exact duplicate TACO image skipped: {path}")
            continue
        taco_seen.add(digest)
        valid = [(ann, clip_coco_box(ann.get("bbox", []), width, height))
                 for ann in annotations[info["id"]]]
        valid = [(ann, box) for ann, box in valid if box is not None]
        # Do not turn invalid annotation records into false negatives.
        if annotations[info["id"]] and not valid:
            warnings.append(f"No valid boxes for annotated image: {path}")
            continue
        candidates.append((info, path, valid, digest))
    if missing and not allow_missing_taco:
        raise FileNotFoundError(f"{len(missing)} TACO images missing or invalid. Examples: "
                                + "; ".join(missing[:5]) +
                                ". Complete the download or explicitly use --allow-missing-taco.")
    warnings.extend(f"Missing/invalid TACO image: {m}" for m in missing)
    taco_splits = split_items(candidates, rng)
    stage = Path(tempfile.mkdtemp(prefix=".prepare-", dir=work))
    try:
        print("Converting TACO COCO boxes to YOLO format and extracting material crops...",
              flush=True)
        detector_counts = Counter()
        for split, items in taco_splits.items():
            img_dir, lbl_dir = stage / "yolo" / "images" / split, stage / "yolo" / "labels" / split
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)
            for info, path, valid, digest in items:
                ident = f"taco_{int(info['id']):07d}_{digest[:10]}"
                im = annotation_rgb(path, int(info["width"]), int(info["height"]))
                ow, oh = im.size
                im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                iw, ih = im.size
                sx, sy = iw/ow, ih/oh
                image_rel = f"yolo/images/{split}/{ident}.jpg"
                im.save(stage / image_rel, quality=94)
                lines = []
                for j, (ann, box) in enumerate(valid):
                    x1, y1, x2, y2 = box
                    # YOLO: class x_center y_center width height, normalised.
                    lines.append(f"0 {(x1+x2)/(2*ow):.8f} {(y1+y2)/(2*oh):.8f} "
                                 f"{(x2-x1)/ow:.8f} {(y2-y1)/oh:.8f}")
                    category = categories.get(ann["category_id"], "Unmapped")
                    label = TACO_MAP.get(category.casefold())
                    scaled = (x1*sx, y1*sy, x2*sx, y2*sy)
                    if (x2-x1)*sx < 12 or (y2-y1)*sy < 12 or ann.get("iscrowd", 0):
                        label = None
                    detection_gt.append(dict(image=image_rel, split=split,
                                             x1=x1/ow, y1=y1/oh, x2=x2/ow, y2=y2/oh,
                                             category=category, material_label="" if label is None else label,
                                             annotation_id=ann.get("id", j)))
                    if label is None:
                        taco_mapping_counts[f"Unmapped/tiny/crowd: {category}"] += 1
                        continue
                    crop_rel = f"crops/{split}/{ident}_{j:04d}.jpg"
                    crop_path = stage / crop_rel
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    crop_box(im, scaled).save(crop_path, quality=94)
                    classification.append(dict(path=crop_rel, label=label, material=CLASSES[label],
                                               source="TACO", split=split, group=f"taco:{digest}"))
                    taco_mapping_counts[f"{category} -> {CLASSES[label]}"] += 1
                (lbl_dir / f"{ident}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                        encoding="utf-8")
                detector_counts[f"{split}_images"] += 1
                detector_counts[f"{split}_boxes"] += len(lines)
                im.close()
            if not detector_counts[f"{split}_boxes"]:
                raise ValueError(f"TACO {split} split has no valid objects; need more images.")
        # JSON is a valid YAML document; absolute root avoids working-directory ambiguity.
        write_json(stage / "taco.yaml", {"path": str(final), "train": "yolo/images/train",
                   "val": "yolo/images/val", "test": "yolo/images/test", "names": {0: "waste"}})
        write_csv(stage / "classification.csv", classification,
                  ("path", "label", "material", "source", "split", "group"))
        write_csv(stage / "taco_ground_truth.csv", detection_gt,
                  ("image", "split", "x1", "y1", "x2", "y2", "category",
                   "material_label", "annotation_id"))
        groups = defaultdict(set)
        for row in classification:
            groups[row["group"]].add(row["split"])
        assert all(len(splits) == 1 for splits in groups.values()), "Data leakage detected!"
        counts = Counter(f"{r['source']}/{r['split']}/{r['material']}" for r in classification)
        summary = {"seed": seed, "classes": list(CLASSES),
                   "classification_counts": dict(sorted(counts.items())),
                   "detection_counts": dict(detector_counts),
                   "taco_mapping": dict(sorted(taco_mapping_counts.items())),
                   "warnings": warnings, "missing_taco_images": len(missing),
                   "realwaste_location": str(Path(realwaste).resolve()),
                   "taco_annotation": str(json_path)}
        write_json(stage / "dataset_summary.json", summary)
        stage.rename(final)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print("Prepared:", final)
    print("Classification images/crops:", len(classification))
    print("TACO detector counts:", dict(detector_counts))
    print("Warnings:", len(warnings), "(see dataset_summary.json)")
    return final

# %% 3. Preprocessing and classifier models
def letterbox(image, size=SIZE):
    image = ImageOps.contain(image.convert("RGB"), (size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (127, 127, 127))
    canvas.paste(image, ((size-image.width)//2, (size-image.height)//2))
    return canvas

def preprocess_image(image, grabcut=False):
    """Apply exactly the same preprocessing to train, val, test and deployment."""
    image = letterbox(image)
    if not grabcut:
        return image
    import cv2
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, (4, 4, SIZE-8, SIZE-8), bg, fg, 2, cv2.GC_INIT_WITH_RECT)
        foreground = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD])
        if .025 <= foreground.mean() <= .95:
            rgb = np.array(image)
            return Image.fromarray(np.where(foreground[..., None], rgb, 127).astype(np.uint8))
    except cv2.error:
        pass
    return image  # Fallback if segmentation fails.

def set_seed(seed=SEED):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False

def select_device(device="auto"):
    import torch
    device = str(device)
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        # CPU on macOS by default for maximum compatibility; --device mps is optional.
        return torch.device("cpu")
    if device.isdigit():
        device = f"cuda:{device}"
    if device == "cuda":
        device = "cuda:0"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available. Use --device cpu or install CUDA PyTorch.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS not available. Use --device cpu.")
    return torch.device(device)

def transforms_for(training):
    from torchvision import transforms as T
    sequence = []
    if training:
        sequence += [T.RandomHorizontalFlip(), T.RandomRotation(12, fill=127),
                     T.ColorJitter(brightness=.20, contrast=.20, saturation=.15)]
    # Identical RGB input and normalization for both classifier families.
    sequence += [T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))]
    return T.Compose(sequence)

class MaterialDataset:
    """Torch DataLoader-compatible; no torch imports until training starts."""
    def __init__(self, prepared, rows, training=False, grabcut=False):
        self.prepared = Path(prepared)
        self.rows = rows
        self.transform = transforms_for(training)
        self.grabcut = grabcut
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        path = self.prepared / row["path"]  # absolute RealWaste paths also work
        im = preprocess_image(read_rgb(path), self.grabcut)
        return self.transform(im), int(row["label"])

def get_rows(prepared, split, data_source="combined"):
    rows = read_csv(Path(prepared) / "classification.csv")
    return [r for r in rows if r["split"] == split and
            (data_source == "combined" or r["source"] == "RealWaste")]

def build_classifier(name, pretrained=False):
    import torch.nn as nn
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    if name == "cnn":
        def block(a, b):
            return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b),
                    nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        return nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128),
                             *block(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                             nn.Dropout(.35), nn.Linear(256, len(CLASSES)))
    if name == "mobilenetv2":
        model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
        return model
    raise ValueError(name)

def model_path(work_dir, name="mobilenetv2", data_source="combined", grabcut=False):
    return Path(work_dir).resolve() / "models" / f"{name}_{data_source}_{'grabcut' if grabcut else 'raw'}.pt"

def loader_for(prepared, rows, batch, training, grabcut, workers=0, seed=SEED):
    import torch
    if not rows:
        raise ValueError("No samples in the requested split.")
    dataset = MaterialDataset(prepared, rows, training, grabcut)
    gen = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=training,
                                      num_workers=workers, generator=gen,
                                      pin_memory=torch.cuda.is_available())

def run_epoch(model, loader, criterion, device, optimizer=None, freeze_bn=False):
    import torch
    training = optimizer is not None
    model.train(training)
    if training and freeze_bn:
        # Keep transfer-learned batch-normalization statistics stable.
        model.features.eval()
    total, correct, n = 0., 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            n += y.size(0)
            total += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
    return total/n, correct/n

# %% 4. Train CNN and MobileNetV2
def train_classifier(work_dir="runs/wastevision", name="mobilenetv2", epochs=EPOCHS,
                     batch=32, device="auto", data_source="combined", grabcut=False,
                     workers=0, seed=SEED, pretrained=True):
    import torch
    import torch.nn as nn
    work = Path(work_dir).resolve()
    prepared = work / "prepared"
    if epochs < 1 or batch < 1:
        raise ValueError("epochs and batch must be positive.")
    set_seed(seed)
    dev = select_device(device)
    train_rows = get_rows(prepared, "train", data_source)
    val_rows = get_rows(prepared, "val", data_source)
    train_dl = loader_for(prepared, train_rows, batch, True, grabcut, workers, seed)
    val_dl = loader_for(prepared, val_rows, batch, False, grabcut, workers, seed)
    counts = np.bincount([int(r["label"]) for r in train_rows], minlength=len(CLASSES))
    if np.any(counts == 0):
        raise ValueError("Every RealWaste material must have training samples.")
    weights = torch.tensor(len(train_rows)/(len(CLASSES)*counts), dtype=torch.float32, device=dev)
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = build_classifier(name, pretrained=(name == "mobilenetv2" and pretrained)).to(dev)
    transfer = name == "mobilenetv2" and pretrained
    if transfer:
        for p in model.features.parameters():
            p.requires_grad = False
        optimizer = torch.optim.AdamW([{"params": model.features.parameters(), "lr": 1e-4},
                                       {"params": model.classifier.parameters(), "lr": 1e-3}],
                                      weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    path = model_path(work, name, data_source, grabcut)
    path.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    warmup = min(3, max(1, epochs//2))
    print(f"Training {name} on {data_source}; {len(train_rows)} train, {len(val_rows)} validation, device={dev}")
    for epoch in range(1, epochs+1):
        if transfer and epoch == warmup+1:
            # Fine-tune only the final MobileNet feature blocks, with lower LR.
            for p in model.features[-4:].parameters():
                p.requires_grad = True
        train_loss, train_acc = run_epoch(model, train_dl, criterion, dev, optimizer, transfer)
        val_loss, val_acc = run_epoch(model, val_dl, criterion, dev)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                            val_loss=val_loss, val_accuracy=val_acc))
        print(f"Epoch {epoch:02d}/{epochs}: loss={train_loss:.4f}, acc={train_acc:.3f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({"model": name, "state_dict": model.state_dict(),
                        "classes": list(CLASSES), "size": SIZE, "grabcut": grabcut,
                        "data_source": data_source, "epoch": epoch, "val_loss": val_loss,
                        "pretrained": bool(transfer), "seed": seed}, path)
    write_csv(path.with_suffix(".history.csv"), history, tuple(history[0]))
    plot_history(history, path.with_suffix(".history.png"))
    print("Best classifier saved:", path)
    return path

def plot_history(history, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(10, 4))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for ax, metric in zip(axes, ("loss", "accuracy")):
        ax.plot([r["epoch"] for r in history], [r["train_"+metric] for r in history], label="train")
        ax.plot([r["epoch"] for r in history], [r["val_"+metric] for r in history], label="validation")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=metric.title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.clear()

def load_classifier(path, device="auto"):
    import torch
    dev = select_device(device)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {path}. Train first.")
    # Only load our state-dict format, never an arbitrary pickled model.
    checkpoint = torch.load(path, map_location=dev, weights_only=True)
    if checkpoint["classes"] != list(CLASSES) or checkpoint["size"] != SIZE:
        raise ValueError("Classifier checkpoint does not match this project's class order or input size.")
    model = build_classifier(checkpoint["model"], pretrained=False).to(dev)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint, dev

# %% 5. Train and evaluate TACO YOLO detector
def yolo_device(device):
    dev = select_device(device)
    return (dev.index if dev.index is not None else 0) if dev.type == "cuda" else dev.type

def train_detector(work_dir="runs/wastevision", epochs=EPOCHS, batch=8, imgsz=640,
                   device="auto", weights="yolov8n.pt", workers=0):
    from ultralytics import YOLO
    work = Path(work_dir).resolve()
    yaml_path = work / "prepared" / "taco.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError("Run the prepare step first.")
    detector = YOLO(weights)  # official pretrained generic YOLO weights; fine-tune on TACO
    detector.train(data=str(yaml_path), epochs=epochs, batch=batch, imgsz=imgsz,
                   device=yolo_device(device), workers=workers, seed=SEED,
                   project=str(work / "yolo_runs"), name="taco_waste",
                   patience=epochs, exist_ok=False, plots=True)
    best = Path(detector.trainer.best)
    if not best.is_file():
        raise RuntimeError("YOLO training did not produce best.pt.")
    dest = work / "models" / "yolo_waste.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)
    print("Best YOLO model saved:", dest)
    return dest

def evaluate_detector(work_dir="runs/wastevision", detector_path=None, batch=8, imgsz=640,
                      device="auto"):
    from ultralytics import YOLO
    work = Path(work_dir).resolve()
    path = Path(detector_path) if detector_path else work / "models" / "yolo_waste.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Detector checkpoint not found: {path}")
    model = YOLO(str(path))
    metrics = model.val(data=str(work / "prepared" / "taco.yaml"), split="test",
                        batch=batch, imgsz=imgsz, device=yolo_device(device), workers=0,
                        project=str(work / "evaluation"), name="yolo_test", plots=True)
    values = {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
              "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map)}
    write_json(work / "evaluation" / "yolo_metrics.json", values)
    print(json.dumps(values, indent=2))
    return values

# %% 6. Classification model evaluation
def classifier_scores(y_true, y_pred):
    from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                                 classification_report, confusion_matrix)
    labels = list(range(len(CLASSES)))
    # TACO contains only a subset of RealWaste classes. Macro scores are taken over
    # classes with true support in the evaluated source; full matrix retains all 9.
    supported = sorted(set(y_true))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=supported,
                                                 average="macro", zero_division=0)
    return {"samples": len(y_true), "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f),
            "macro_classes": [CLASSES[i] for i in supported],
            "report": classification_report(y_true, y_pred, labels=labels,
                                             target_names=list(CLASSES), zero_division=0,
                                             output_dict=True),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}

def plot_confusion(matrix, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from sklearn.metrics import ConfusionMatrixDisplay
    fig = Figure(figsize=(10, 9))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=CLASSES).plot(
        ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues", values_format="d")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.clear()

def evaluate_classifier(work_dir="runs/wastevision", checkpoint=None, batch=32, device="auto"):
    import torch
    work = Path(work_dir).resolve()
    checkpoint = Path(checkpoint) if checkpoint else model_path(work)
    model, config, dev = load_classifier(checkpoint, device)
    prepared = work / "prepared"
    # Both RealWaste-only and combined models use the SAME test sets.
    rows = get_rows(prepared, "test", "combined")
    result = {}
    out = work / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    for source in ("All", "RealWaste", "TACO"):
        subset = [r for r in rows if source == "All" or r["source"] == source]
        if not subset:
            continue
        dl = loader_for(prepared, subset, batch, False, config["grabcut"], 0)
        true, pred = [], []
        with torch.inference_mode():
            for x, y in dl:
                prediction = model(x.to(dev)).argmax(1).cpu().tolist()
                true.extend(y.tolist())
                pred.extend(prediction)
        result[source] = classifier_scores(true, pred)
        plot_confusion(result[source]["confusion_matrix"], out / f"{checkpoint.stem}_{source}_cm.png")
        print(f"{checkpoint.stem} / {source}: accuracy={result[source]['accuracy']:.4f}, "
              f"macro F1={result[source]['macro_f1']:.4f}")
    write_json(out / f"{checkpoint.stem}_metrics.json", result)
    return result

# %% 7. Automatic YOLO + classifier inference
class WasteVision:
    def __init__(self, work_dir="runs/wastevision", classifier_path=None, detector_path=None,
                 device="auto", det_conf=.35, cls_conf=.65, imgsz=640):
        from ultralytics import YOLO
        work = Path(work_dir).resolve()
        self.model, self.config, self.device = load_classifier(
            classifier_path or model_path(work), device)
        detector_path = Path(detector_path) if detector_path else work / "models" / "yolo_waste.pt"
        if not detector_path.is_file():
            raise FileNotFoundError(f"Train the custom TACO detector first: {detector_path}")
        self.detector = YOLO(str(detector_path))
        names = self.detector.names
        if len(names) != 1 or list(names.values() if isinstance(names, dict) else names) != ["waste"]:
            raise ValueError("Expected the project's one-class 'waste' YOLO detector.")
        self.det_device = yolo_device(device)
        self.transform = transforms_for(False)
        self.det_conf, self.cls_conf, self.imgsz = det_conf, cls_conf, imgsz

    def classify_crops(self, images):
        import torch
        if not images:
            return []
        tensors = [self.transform(preprocess_image(im, self.config["grabcut"])) for im in images]
        with torch.inference_mode():
            probs = torch.softmax(self.model(torch.stack(tensors).to(self.device)), dim=1)
            scores, indices = probs.max(1)
        return [(int(i), float(s)) for i, s in zip(indices.cpu().tolist(), scores.cpu().tolist())]

    def predict(self, image):
        """Input is a PIL RGB image, not a BGR webcam frame."""
        image = image.convert("RGB")
        # Ultralytics interprets ndarray inputs as BGR, so use PIL RGB explicitly.
        results = self.detector.predict(source=image, imgsz=self.imgsz, conf=self.det_conf,
                                        iou=.5, max_det=30, device=self.det_device, verbose=False)[0]
        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return []
        coords = boxes.xyxy.cpu().numpy()
        det_scores = boxes.conf.cpu().numpy()
        crops, kept = [], []
        for box, score in zip(coords, det_scores):
            x1, y1, x2, y2 = map(float, box)
            x1, x2 = max(0., x1), min(float(image.width), x2)
            y1, y2 = max(0., y1), min(float(image.height), y2)
            if x2-x1 < 4 or y2-y1 < 4:
                continue
            fixed = (x1, y1, x2, y2)
            crops.append(crop_box(image, fixed))
            kept.append((fixed, float(score)))
        classified = self.classify_crops(crops)
        return [{"box": list(box), "detector_score": det_score,
                 "predicted_index": label, "raw_material": CLASSES[label],
                 "classification_score": score,
                 "material": CLASSES[label] if score >= self.cls_conf else "Uncertain"}
                for (box, det_score), (label, score) in zip(kept, classified)]

def draw_predictions(bgr, predictions, fps=None):
    import cv2
    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    for p in predictions:
        x1, y1, x2, y2 = map(int, p["box"])
        x1, x2 = max(0, x1), min(w-1, x2)
        y1, y2 = max(0, y1), min(h-1, y2)
        color = (0, 175, 90) if p["material"] != "Uncertain" else (0, 165, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{p['material']} cls:{p['classification_score']:.0%} det:{p['detector_score']:.0%}"
        cv2.putText(canvas, label, (x1, max(18, y1-7)), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, color, 2, cv2.LINE_AA)
    title = f"Objects: {len(predictions)}" + (f" | {fps:.1f} FPS" if fps is not None else "")
    if not predictions:
        title += " | No waste detected"
    cv2.putText(canvas, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 3)
    cv2.putText(canvas, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 20, 20), 1)
    return canvas

def predict_image(vision, source, output="prediction.jpg", show=False):
    import cv2
    image = read_rgb(source)
    predictions = vision.predict(image)
    canvas = draw_predictions(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), predictions)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # PIL saving supports Unicode file names on Windows.
    Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(output)
    write_json(output.with_suffix(".predictions.json"), predictions)
    print(json.dumps(predictions, indent=2))
    if show:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 7))
        plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()
    return predictions

def classify_image(source, checkpoint, device="auto", cls_conf=.65):
    """Classifier-only diagnostic: test a tightly cropped, single-object photo."""
    import torch
    model, config, dev = load_classifier(checkpoint, device)
    tensor = transforms_for(False)(preprocess_image(read_rgb(source), config["grabcut"]))
    with torch.inference_mode():
        score, label = torch.softmax(model(tensor[None].to(dev)), dim=1).max(1)
    idx, confidence = label.item(), score.item()
    result = dict(material=CLASSES[idx] if confidence >= cls_conf else "Uncertain",
                  raw_material=CLASSES[idx], classification_score=confidence)
    print(json.dumps(result, indent=2))
    return result

def open_camera(index=0):
    import cv2
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
        cap.release()
    raise RuntimeError(f"Camera {index} cannot be opened. Try index 1 or 2, enable camera permissions, "
                       "close other camera apps, and run locally (not cloud/Colab/WSL without camera passthrough). "
                       "Use image testing while diagnosing camera access.")

def webcam(vision, index=0, width=640, height=480):
    """Real-time multi-object detection; Q/Esc exits; S saves an annotated frame."""
    import cv2
    cap = open_camera(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    smoothed_fps, failures = 0., 0
    try:
        while True:
            start = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 10:
                    raise RuntimeError("Camera stopped delivering frames.")
                time.sleep(.05)
                continue
            failures = 0
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            predictions = vision.predict(image)
            fps = 1/max(time.perf_counter()-start, 1e-6)
            smoothed_fps = fps if not smoothed_fps else .9*smoothed_fps+.1*fps
            view = draw_predictions(frame, predictions, smoothed_fps)
            cv2.imshow("WasteVision | Q quit | S save", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = Path("captures") / f"waste_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                name.parent.mkdir(exist_ok=True)
                Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)).save(name)
                write_json(name.with_suffix(".json"), predictions)
                print("Saved", name)
    finally:
        cap.release()
        cv2.destroyAllWindows()

# %% 8. End-to-end pipeline evaluation (TACO held-out images)
def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter = max(0, min(ax2, bx2)-max(ax1, bx1))*max(0, min(ay2, by2)-max(ay1, by1))
    union = max(0, ax2-ax1)*max(0, ay2-ay1)+max(0, bx2-bx1)*max(0, by2-by1)-inter
    return inter/union if union else 0.

def evaluate_pipeline(vision, work_dir="runs/wastevision", iou_threshold=.5):
    """Greedy detector-confidence matching against ALL TACO GT boxes.
    Material metrics are restricted to conservatively mapped, supported objects.
    Detection misses and low-confidence material predictions count as failures.
    """
    work = Path(work_dir).resolve()
    prepared = work / "prepared"
    by_image = defaultdict(list)
    for row in read_csv(prepared / "taco_ground_truth.csv"):
        if row["split"] == "test":
            by_image[row["image"]].append(row)
    n_images, predicted, matched, all_gt = 0, 0, 0, 0
    mapped_gt, mapped_matched, correct, rejected = 0, 0, 0, 0
    seconds = 0.
    for path in sorted((prepared / "yolo" / "images" / "test").glob("*.jpg")):
        image = read_rgb(path)
        rows = by_image[path.relative_to(prepared).as_posix()]
        truth = [(float(r["x1"])*image.width, float(r["y1"])*image.height,
                  float(r["x2"])*image.width, float(r["y2"])*image.height) for r in rows]
        all_gt += len(rows)
        mapped_gt += sum(r["material_label"] != "" for r in rows)
        start = time.perf_counter()
        preds = vision.predict(image)
        seconds += time.perf_counter()-start
        n_images += 1
        predicted += len(preds)
        used = set()
        for p in sorted(preds, key=lambda item: -item["detector_score"]):
            choices = [(iou(p["box"], box), j) for j, box in enumerate(truth) if j not in used]
            overlap, j = max(choices, default=(0., -1))
            if j < 0 or overlap < iou_threshold:
                continue
            used.add(j)
            matched += 1
            if rows[j]["material_label"] == "":
                continue
            mapped_matched += 1
            if p["material"] == "Uncertain":
                rejected += 1
            elif p["predicted_index"] == int(rows[j]["material_label"]):
                correct += 1
    div = lambda a, b: a/b if b else None
    metrics = {"test_images": n_images, "ground_truth_objects": all_gt,
               "predicted_objects": predicted, "matched_objects": matched,
               "iou_threshold": iou_threshold, "det_conf": vision.det_conf,
               "cls_conf": vision.cls_conf, "detection_precision_at_threshold": div(matched, predicted),
               "detection_recall_at_threshold": div(matched, all_gt),
               "mapped_ground_truth": mapped_gt, "mapped_matched": mapped_matched,
               "rejected_mapped_matches": rejected, "correct_material_and_detection": correct,
               "material_accuracy_on_matched_mapped_including_rejections": div(correct, mapped_matched),
               "end_to_end_material_recall": div(correct, mapped_gt),
               "mean_inference_ms": div(seconds*1000, n_images),
               "inference_images_per_second": div(n_images, seconds)}
    write_json(work / "evaluation" / "pipeline_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    return metrics

# %% 9. Command-line interface
def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    def common(command, description):
        s = sub.add_parser(command, help=description)
        s.add_argument("--work-dir", default="runs/wastevision")
        return s
    def device_options(s, batch=8):
        s.add_argument("--device", default="auto", help="auto, cpu, cuda:0, 0, or mps")
        s.add_argument("--batch", type=int, default=batch)
    s = common("prepare", "Prepare RealWaste and COCO-format TACO datasets")
    s.add_argument("--realwaste", required=True)
    s.add_argument("--taco", required=True)
    s.add_argument("--taco-json")
    s.add_argument("--taco-images")
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--allow-missing-taco", action="store_true")
    s = common("train-yolo", "Fine-tune pretrained YOLOv8n on TACO")
    device_options(s)
    s.add_argument("--epochs", type=int, default=EPOCHS)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--weights", default="yolov8n.pt")
    s.add_argument("--workers", type=int, default=0)
    s = common("train-classifiers", "Train CNN, MobileNetV2 or both")
    device_options(s, 32)
    s.add_argument("--model", choices=["both", "cnn", "mobilenetv2"], default="both")
    s.add_argument("--epochs", type=int, default=EPOCHS)
    s.add_argument("--data-source", choices=["combined", "realwaste"], default="combined")
    s.add_argument("--grabcut", action="store_true")
    s.add_argument("--workers", type=int, default=0)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--no-pretrained", action="store_true",
                   help="Use random MobileNetV2 weights instead of ImageNet transfer learning")
    s = common("eval-yolo", "Evaluate detection on the held-out TACO test split")
    device_options(s)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--detector")
    s = common("eval-classifiers", "Evaluate selected or all saved classifier checkpoints")
    device_options(s, 32)
    s.add_argument("--classifier")
    s = common("classify-image", "Single-object classifier-only diagnostic")
    s.add_argument("--source", required=True)
    s.add_argument("--classifier")
    s.add_argument("--device", default="auto")
    s.add_argument("--cls-conf", type=float, default=.65)
    for command, desc in [("image", "Detect and classify all waste objects in an image"),
                          ("webcam", "Automatic live webcam object detection"),
                          ("eval-pipeline", "End-to-end evaluation on held-out TACO images")]:
        s = common(command, desc)
        s.add_argument("--device", default="auto")
        s.add_argument("--classifier")
        s.add_argument("--detector")
        s.add_argument("--imgsz", type=int, default=640)
        s.add_argument("--det-conf", type=float, default=.35)
        s.add_argument("--cls-conf", type=float, default=.65)
        if command == "image":
            s.add_argument("--source", required=True)
            s.add_argument("--output", default="prediction.jpg")
            s.add_argument("--show", action="store_true")
        elif command == "webcam":
            s.add_argument("--camera", type=int, default=0)
            s.add_argument("--width", type=int, default=640)
            s.add_argument("--height", type=int, default=480)
        else:
            s.add_argument("--iou", type=float, default=.5)
    return p

def main(argv=None):
    args = parser().parse_args(argv)
    a = args
    if a.command == "prepare":
        prepare_data(a.realwaste, a.taco, a.work_dir, a.taco_json, a.taco_images,
                     a.seed, a.allow_missing_taco)
    elif a.command == "train-yolo":
        train_detector(a.work_dir, a.epochs, a.batch, a.imgsz, a.device, a.weights, a.workers)
    elif a.command == "train-classifiers":
        names = ("cnn", "mobilenetv2") if a.model == "both" else (a.model,)
        for name in names:
            train_classifier(a.work_dir, name, a.epochs, a.batch, a.device, a.data_source,
                             a.grabcut, a.workers, a.seed, not a.no_pretrained)
    elif a.command == "eval-yolo":
        evaluate_detector(a.work_dir, a.detector, a.batch, a.imgsz, a.device)
    elif a.command == "eval-classifiers":
        paths = [Path(a.classifier)] if a.classifier else sorted(
            (Path(a.work_dir) / "models").glob("cnn_*.pt")) + sorted(
            (Path(a.work_dir) / "models").glob("mobilenetv2_*.pt"))
        if not paths:
            raise FileNotFoundError("No classifier checkpoints. Train classifiers first.")
        for path in paths:
            evaluate_classifier(a.work_dir, path, a.batch, a.device)
    elif a.command == "classify-image":
        classify_image(a.source, a.classifier or model_path(a.work_dir), a.device, a.cls_conf)
    else:
        if not (0 <= a.det_conf <= 1 and 0 <= a.cls_conf <= 1):
            raise ValueError("Confidence thresholds must lie between zero and one.")
        vision = WasteVision(a.work_dir, a.classifier, a.detector, a.device,
                             a.det_conf, a.cls_conf, a.imgsz)
        if a.command == "image":
            predict_image(vision, a.source, a.output, a.show)
        elif a.command == "webcam":
            webcam(vision, a.camera, a.width, a.height)
        elif a.command == "eval-pipeline":
            evaluate_pipeline(vision, a.work_dir, a.iou)

if __name__ == "__main__":
    main()
