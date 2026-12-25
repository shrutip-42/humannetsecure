from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import models, transforms
import torch
import torch.nn as nn
import os


# =====================================
# CREATE FASTAPI APP
# =====================================

app = FastAPI()


# =====================================
# ALLOW FRONTEND TO CONNECT
# =====================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================
# CREATE UPLOAD FOLDER
# =====================================

os.makedirs("uploads", exist_ok=True)


# =====================================
# LOAD TRAINED EFFICIENTNET-B0
# =====================================

model = models.efficientnet_b0(weights=None)

# 2 classes: Fake and Real
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    2
)


# =====================================
# MODEL PATH
# =====================================

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "efficientnet_b0_best.pth"
)


# =====================================
# LOAD MODEL
# =====================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# =====================================
# CLASS MAPPING
# =====================================

class_to_idx = checkpoint["class_to_idx"]

idx_to_class = {
    value: key
    for key, value in class_to_idx.items()
}


# =====================================
# IMAGE PREPROCESSING
# =====================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =====================================
# HOME
# =====================================

@app.get("/")
def home():
    return {
        "message": "Deepfake Detection Backend is Running"
    }


# =====================================
# PREDICTION
# =====================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Save uploaded image
    path = os.path.join(
        "uploads",
        file.filename
    )

    with open(path, "wb") as f:
        f.write(await file.read())


    # Open image
    image = Image.open(path).convert("RGB")


    # Preprocess image
    image = transform(image)

    # Add batch dimension
    image = image.unsqueeze(0)


    # =================================
    # MODEL PREDICTION
    # =================================

    with torch.no_grad():

        output = model(image)

        probability = torch.softmax(
            output,
            dim=1
        )

        confidence, prediction = torch.max(
            probability,
            1
        )


    # Convert prediction number
    # to class name
    result = idx_to_class[
        prediction.item()
    ]


    # =================================
    # RETURN RESULT
    # =================================

    return {
        "prediction": result,
        "confidence": round(
            confidence.item() * 100,
            2
        )
    }