import os
from pathlib import Path
import torch
import torch.nn as nn
import cv2
import numpy as np
import pandas as pd
from torchvision import models, transforms
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score, confusion_matrix

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE = Path(__file__).resolve().parent
MODELS = {                                     
    "old": "efficientnet_b0_best.pth",
    "new": "efficientnet_b0_gravex_best.pth",
}

def find_weights(filename):
    hits = [h for h in BASE.rglob(filename) if "venv" not in h.parts]
    if not hits:
        raise FileNotFoundError(
            f"Could not find {filename} anywhere under {BASE}.\n"
            f"In Command Prompt, run:  dir /s /b {filename}   (from your project folder)\n"
            f"then copy the file next to this script, or paste its full path into MODELS."
        )
    print(f"Using {filename}: {hits[0]}")
    return hits[0]
DATA_DIR = "test_faces"      # test_faces/real/*.jpg  and  test_faces/ai/*.jpg
FAKE_INDEX = 0               # class_to_idx is {"Fake": 0, "Real": 1}
MODES = {"crop": True, "nocrop": False}   # run both: crop = my face crop; nocrop = whole image, like a plain upload

# Checked against two training scripts: Resize(224,224) + ImageNet normalisation,
# a 2-output head, Fake = 0 / Real = 1, and checkpoints saved as dicts with "model_state_dict".
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_model(path):
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(DEVICE).eval()

_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def load_image(img_path, crop):
    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")   # fix phone-photo rotation
    if not crop:
        return img
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    faces = _cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        print(f"  [no face found, using whole image] {os.path.basename(img_path)}")
        return img
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])          # largest face
    pad = int(0.2 * max(w, h))                                    # small margin around the face
    box = (max(x - pad, 0), max(y - pad, 0), min(x + w + pad, img.width), min(y + h + pad, img.height))
    return img.crop(box).resize((256, 256))

def prob_fake(model, img_path, crop):
    x = transform(load_image(img_path, crop)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(x)
    if out.shape[1] == 1:                       # single-logit head: sigmoid = P(real) since Real = 1
        return 1 - torch.sigmoid(out)[0, 0].item()
    return torch.softmax(out, dim=1)[0, FAKE_INDEX].item()

rows = []
for label_name, y in (("real", 0), ("ai", 1)):
    folder = os.path.join(DATA_DIR, label_name)
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            rows.append((f, label_name, y, os.path.join(folder, f)))
df = pd.DataFrame(rows, columns=["file", "label", "y", "path"])
print(df["label"].value_counts())

for name, filename in MODELS.items():
    model = load_model(find_weights(filename))
    for mode, crop in MODES.items():
        col = f"p_fake_{name}_{mode}"
        df[col] = [prob_fake(model, p, crop) for p in df["path"]]
        auc = roc_auc_score(df["y"], df[col])
        pred = (df[col] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(df["y"], pred, labels=[0, 1]).ravel()
        print(f"\n{name} model, {mode}")
        print(f"  AUC: {auc:.3f}   (0.5 = no better than chance)")
        print(f"  real images flagged as fake: {fp} of {fp + tn}")
        print(f"  AI images caught:            {tp} of {tp + fn}")

df.drop(columns="path").to_csv("deepfake_external_results.csv", index=False)
print("\nSaved deepfake_external_results.csv")