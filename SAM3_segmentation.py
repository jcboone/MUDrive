#!/usr/bin/env python
# coding: utf-8

# In[1]:


from ultralytics.models.sam import SAM3SemanticPredictor
import cv2
import matplotlib.pyplot as plt
import os
from pathlib import Path
import numpy as np

import torch
from torchvision.ops import nms, box_iou
import random

from ultralytics.utils import LOGGER
LOGGER.setLevel("ERROR")

SAM3_PT_FILE = None


# In[2]:


def fmt(i: int) -> str:
    ci = int(clss[i])
    return (f"#{i:>3}  {class_names[ci]:<7}  conf={float(scores[i]):.3f}  "
            f"box={[round(x,1) for x in boxes[i].tolist()]}")


# In[3]:


def save_yolo_labels(path, boxes_xyxy, classes, scores, img_shape):
    h, w = img_shape[:2]
    with open(path, "w") as f:
        for box, cls, conf in zip(boxes_xyxy, classes, scores):
            x1, y1, x2, y2 = box.tolist()
            xc = ((x1 + x2) / 2) / w
            yc = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            f.write(f"{int(cls)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {conf:.4f}\n")


# In[4]:


def save_binary_mask(mask_tensor, path):
    mask = (mask_tensor.cpu().numpy() * 255).astype("uint8")
    cv2.imwrite(str(path), mask)


# In[5]:


def safe_str(s: str) -> str:
    """Filesystem-safe-ish string."""
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


# In[6]:


def iter_scene_camera_roots(root):
    for scene_type_dir in root.iterdir():
        if not scene_type_dir.is_dir():
            continue

        for scene_length_dir in scene_type_dir.iterdir():
            if not scene_length_dir.is_dir():
                continue

            for scene_id_dir in scene_length_dir.iterdir():
                if not scene_id_dir.is_dir():
                    continue

                camera_root = scene_id_dir / "camera"
                if camera_root.exists() and camera_root.is_dir():
                    yield scene_type_dir, scene_length_dir, scene_id_dir, camera_root
                else:
                    pass


# In[7]:


def run_and_save_pass(predictor, img_path, prompts, out_root, tag,
                      iou_thr_class=0.5, iou_thr_global=0.5):

    # Only keep these two outputs:
    #   - final visualization (kept boxes/masks drawn)
    #   - YOLO label txt
    vis_dir   = out_root / tag / "vis"
    label_dir = out_root / tag / "label"
    vis_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    predictor.set_image(img_path)
    results = predictor(text=prompts)
    r = results[0]

    stem = img_path.stem

    boxes  = r.boxes.xyxy
    scores = r.boxes.conf
    clss   = r.boxes.cls

    # If nothing detected, still write an empty label file and a "final" vis of the raw image
    if boxes is None or len(boxes) == 0:
        (label_dir / f"{stem}.txt").write_text("")
        # Save a single "final" vis (no overlays)
        cv2.imwrite(str(vis_dir / f"{stem}_kept.jpg"), r.orig_img)
        return r

    # Per-class NMS
    keep1 = []
    for c in clss.unique():
        idx = torch.where(clss == c)[0]
        keep_c = nms(boxes[idx], scores[idx], iou_thr_class)
        keep1.append(idx[keep_c])
    keep1 = torch.cat(keep1) if len(keep1) else torch.empty(0, dtype=torch.long, device=boxes.device)

    # Global NMS (optional)
    if iou_thr_global and len(keep1) > 0:
        keep2_local = nms(boxes[keep1], scores[keep1], iou_thr_global)
        keep_final = keep1[keep2_local]
    else:
        keep_final = keep1

    # Save ONLY the final visualization (kept only)
    if len(keep_final) > 0:
        keep_list = keep_final.detach().cpu().tolist()
        r_kept = r[keep_list]
        cv2.imwrite(str(vis_dir / f"{stem}_kept.jpg"), r_kept.plot())
    else:
        cv2.imwrite(str(vis_dir / f"{stem}_kept.jpg"), r.orig_img)

    # Labels (kept only)
    label_path = label_dir / f"{stem}.txt"
    if len(keep_final) > 0:
        save_yolo_labels(label_path, boxes[keep_final], clss[keep_final], scores[keep_final], r.orig_img.shape)
    else:
        label_path.write_text("")

    return r



# In[8]:


MAIN_PATH   = None
SCENES_ROOT = Path(MAIN_PATH)

SAM3_PT_FILE = None

CAM_VIEWS = ["front", "back", "left", "right","overhead"]
exts = {".jpg", ".jpeg", ".png"}

class_names_simple = [
    "grass",
    "tree trunk",
    "bush",
    "mud",
    "puddle",
    "water",
    "dirt",
    "snow",
    "sand",
    "tree canopy",
    "foliage",
    "vehicle",
    "rover"
]

class_names_phrases = [
    "tree trunks and branches in the scene",
    "grass patches and ground vegetation",
    "bushes and shrubs near the ground",
    "muddy ground or wet mud",
    "small puddles of standing water on the ground",
    "gravel or small rocks on the ground",
    "water surface like streams or ponds",
    "bare dirt or soil ground",
    "snow patches on the ground",
    "small unmanned vehicles"
]

overrides = dict(
    conf=0.10,
    task="segment",
    mode="predict",
    model=SAM3_PT_FILE,
    half=True,
    save=False,
    verbose=False
)

predictor = SAM3SemanticPredictor(overrides=overrides)


# In[ ]:


for scene_type_dir, scene_length_dir, scene_id_dir, camera_root in iter_scene_camera_roots(SCENES_ROOT):
    scene_type   = scene_type_dir.name
    scene_length = scene_length_dir.name
    scene_id     = scene_id_dir.name

    print(f"\nScene: type={scene_type} | length={scene_length} | id={scene_id}")

    for view in CAM_VIEWS:
        view_dir = camera_root / view
        if not view_dir.exists():
            print(f"  Missing view: {view}")
            continue

        img_paths = sorted([p for p in view_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
        print(f"  {view}: {len(img_paths)} images")

        if len(img_paths) == 0:
            continue

        out_root = view_dir / "SAM_out"  

        for img_idx, img_path in enumerate(img_paths):
            if (img_idx % 10) == 0:
                print(f"    [{view}] {img_idx+1}/{len(img_paths)}: {img_path.name}", flush=True)

            expected_words   = out_root / "words"   / "label" / f"{img_path.stem}.txt"
            expected_phrases = out_root / "phrases" / "label" / f"{img_path.stem}.txt"
            
            if expected_words.exists() and expected_phrases.exists():
                continue

            r_words   = run_and_save_pass(predictor, img_path, class_names_simple, out_root, tag="words")
            r_phrases = run_and_save_pass(predictor, img_path, class_names_phrases, out_root, tag="phrases")



# In[ ]:




