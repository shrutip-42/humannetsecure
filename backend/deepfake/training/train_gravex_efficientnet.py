from pathlib import Path
import json
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "GRAVEX_42K"

MODEL_DIR = BASE_DIR / "models_gravex"
RESULTS_DIR = BASE_DIR / "results_gravex"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MODEL / TRAINING SETTINGS
# ============================================================

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("GRAVEX-42K EfficientNet-B0 Training")
print("=" * 70)

print(f"Device: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("CUDA not available. Training will use CPU.")

print()


# ============================================================
# 3. DATASET PATHS
# ============================================================

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"


required_dirs = [
    TRAIN_DIR / "fake",
    TRAIN_DIR / "real",
    VAL_DIR / "fake",
    VAL_DIR / "real",
    TEST_DIR / "fake",
    TEST_DIR / "real"
]

for folder in required_dirs:
    if not folder.exists():
        raise FileNotFoundError(
            f"Required dataset folder not found:\n{folder}"
        )


print("Dataset structure verified.")
print(f"Dataset: {DATASET_DIR}")
print()


# ============================================================
# 4. TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 5. LOAD DATASETS
# ============================================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_test_transform
)

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=val_test_transform
)


# ============================================================
# 6. VERIFY CLASS MAPPING
# ============================================================

expected_class_to_idx = {
    "fake": 0,
    "real": 1
}

print("Class mapping:")
print(train_dataset.class_to_idx)
print()

if train_dataset.class_to_idx != expected_class_to_idx:
    raise ValueError(
        f"Unexpected class mapping.\n"
        f"Expected: {expected_class_to_idx}\n"
        f"Found: {train_dataset.class_to_idx}"
    )

if val_dataset.class_to_idx != expected_class_to_idx:
    raise ValueError(
        f"Validation class mapping is incorrect.\n"
        f"Found: {val_dataset.class_to_idx}"
    )

if test_dataset.class_to_idx != expected_class_to_idx:
    raise ValueError(
        f"Test class mapping is incorrect.\n"
        f"Found: {test_dataset.class_to_idx}"
    )


# ============================================================
# 7. DATASET COUNTS
# ============================================================

print("Dataset sizes:")
print(f"Train      : {len(train_dataset):,}")
print(f"Validation : {len(val_dataset):,}")
print(f"Test       : {len(test_dataset):,}")
print(f"Total      : {len(train_dataset) + len(val_dataset) + len(test_dataset):,}")
print()

expected_train = 30000
expected_val = 6000
expected_test = 6000

if len(train_dataset) != expected_train:
    print(
        f"WARNING: Expected {expected_train:,} training images "
        f"but found {len(train_dataset):,}."
    )

if len(val_dataset) != expected_val:
    print(
        f"WARNING: Expected {expected_val:,} validation images "
        f"but found {len(val_dataset):,}."
    )

if len(test_dataset) != expected_test:
    print(
        f"WARNING: Expected {expected_test:,} test images "
        f"but found {len(test_dataset):,}."
    )

print()


# ============================================================
# 8. DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# ============================================================
# 9. CREATE EFFICIENTNET-B0
# ============================================================

print("Loading pretrained EfficientNet-B0...")

weights = models.EfficientNet_B0_Weights.DEFAULT

model = models.efficientnet_b0(weights=weights)

num_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    num_features,
    2
)

model = model.to(DEVICE)

print("EfficientNet-B0 ready.")
print()


# ============================================================
# 10. LOSS / OPTIMIZER / SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# ============================================================
# 11. CHECKPOINT PATHS
# ============================================================

# Complete training checkpoint.
# This is used to RESUME training.

LAST_CHECKPOINT_PATH = (
    MODEL_DIR / "efficientnet_b0_gravex_last_checkpoint.pth"
)


# Best validation-loss model.
BEST_MODEL_PATH = (
    MODEL_DIR / "efficientnet_b0_gravex_best.pth"
)


# ============================================================
# 12. TRAINING HISTORY
# ============================================================

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

start_epoch = 0
best_val_loss = float("inf")
best_epoch = 0


# ============================================================
# 13. RESUME TRAINING IF CHECKPOINT EXISTS
# ============================================================

if LAST_CHECKPOINT_PATH.exists():

    print("=" * 70)
    print("PREVIOUS CHECKPOINT FOUND")
    print("=" * 70)

    print(f"Checkpoint: {LAST_CHECKPOINT_PATH}")
    print("Loading checkpoint...")

    checkpoint = torch.load(
        LAST_CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1

    best_val_loss = checkpoint["best_val_loss"]

    best_epoch = checkpoint["best_epoch"]

    history = checkpoint["history"]

    print(
        f"Previous training completed through Epoch "
        f"{checkpoint['epoch'] + 1}."
    )

    print(
        f"Resuming from Epoch {start_epoch + 1}."
    )

    print(
        f"Best validation loss so far: "
        f"{best_val_loss:.6f}"
    )

    print(
        f"Best epoch so far: {best_epoch}"
    )

    print()

else:

    print("No previous checkpoint found.")
    print("Starting fresh training from ImageNet-pretrained EfficientNet-B0.")
    print()


# ============================================================
# 14. IF ALL EPOCHS ARE ALREADY COMPLETE
# ============================================================

if start_epoch >= NUM_EPOCHS:

    print("=" * 70)
    print("TRAINING ALREADY COMPLETE")
    print("=" * 70)

    print(
        f"The checkpoint already contains {NUM_EPOCHS} completed epochs."
    )

    print(
        "No additional training will be performed."
    )

    print()

    # Skip directly to final evaluation


# ============================================================
# 15. TRAINING FUNCTIONS
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

    epoch_loss = running_loss / total

    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

    epoch_loss = running_loss / total

    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# 16. TRAIN MODEL
# ============================================================

if start_epoch < NUM_EPOCHS:

    print("=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    print(
        f"Training for up to {NUM_EPOCHS} epochs."
    )

    print(
        f"Starting from Epoch {start_epoch + 1}."
    )

    print()

    for epoch in range(start_epoch, NUM_EPOCHS):

        current_epoch = epoch + 1

        print(
            f"Epoch {current_epoch}/{NUM_EPOCHS}"
        )

        print("-" * 70)

        # -------------------------
        # Training
        # -------------------------

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # -------------------------
        # Validation
        # -------------------------

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion
        )

        # -------------------------
        # Scheduler
        # -------------------------

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # -------------------------
        # Save history
        # -------------------------

        history["train_loss"].append(train_loss)

        history["train_accuracy"].append(train_accuracy)

        history["val_loss"].append(val_loss)

        history["val_accuracy"].append(val_accuracy)

        # -------------------------
        # Check best model
        # -------------------------

        is_best = val_loss < best_val_loss

        if is_best:

            best_val_loss = val_loss

            best_epoch = current_epoch

            torch.save(
                {
                    "model_state_dict": copy.deepcopy(
                        model.state_dict()
                    ),
                    "class_to_idx": train_dataset.class_to_idx,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_val_loss
                },
                BEST_MODEL_PATH
            )

            print(
                "★ New best model saved."
            )

        # -------------------------
        # Save complete checkpoint
        # -------------------------

        checkpoint = {
            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "best_val_loss": best_val_loss,

            "best_epoch": best_epoch,

            "history": history,

            "class_to_idx": train_dataset.class_to_idx,

            "num_epochs": NUM_EPOCHS,

            "image_size": IMAGE_SIZE,

            "batch_size": BATCH_SIZE,

            "learning_rate": LEARNING_RATE
        }

        torch.save(
            checkpoint,
            LAST_CHECKPOINT_PATH
        )

        # -------------------------
        # Save history JSON
        # -------------------------

        with open(
            RESULTS_DIR / "training_history.json",
            "w"
        ) as f:

            json.dump(
                history,
                f,
                indent=4
            )

        # -------------------------
        # Print results
        # -------------------------

        print(
            f"Train Loss     : {train_loss:.6f}"
        )

        print(
            f"Train Accuracy : {train_accuracy:.4f}"
        )

        print(
            f"Val Loss       : {val_loss:.6f}"
        )

        print(
            f"Val Accuracy   : {val_accuracy:.4f}"
        )

        print(
            f"Learning Rate  : {current_lr:.8f}"
        )

        print(
            f"Best Epoch     : {best_epoch}"
        )

        print(
            f"Best Val Loss  : {best_val_loss:.6f}"
        )

        print()

        print(
            f"Checkpoint saved after Epoch {current_epoch}."
        )

        print()

    print("=" * 70)
    print("TRAINING FINISHED")
    print("=" * 70)
    print()


# ============================================================
# 17. SAVE FINAL TRAINING HISTORY
# ============================================================

with open(
    RESULTS_DIR / "training_history.json",
    "w"
) as f:

    json.dump(
        history,
        f,
        indent=4
    )


# ============================================================
# 18. TRAINING ACCURACY CURVE
# ============================================================

epochs_completed = range(
    1,
    len(history["train_accuracy"]) + 1
)

plt.figure(figsize=(8, 6))

plt.plot(
    epochs_completed,
    history["train_accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs_completed,
    history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("GRAVEX-42K Training and Validation Accuracy")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "accuracy_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# 19. TRAINING LOSS CURVE
# ============================================================

plt.figure(figsize=(8, 6))

plt.plot(
    epochs_completed,
    history["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs_completed,
    history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GRAVEX-42K Training and Validation Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "loss_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# 20. LOAD BEST MODEL FOR FINAL TESTING
# ============================================================

if not BEST_MODEL_PATH.exists():

    raise FileNotFoundError(
        "Best model checkpoint was not found:\n"
        f"{BEST_MODEL_PATH}"
    )


print("=" * 70)
print("LOADING BEST MODEL FOR FINAL TESTING")
print("=" * 70)

best_checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    best_checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

print(
    f"Best Epoch: {best_checkpoint['best_epoch']}"
)

print(
    f"Best Validation Loss: "
    f"{best_checkpoint['best_validation_loss']:.6f}"
)

print()


# ============================================================
# 21. TEST MODEL
# ============================================================

model.eval()

test_running_loss = 0.0

all_labels = []
all_predictions = []

total_test = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, labels)

        test_running_loss += (
            loss.item() * images.size(0)
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        total_test += labels.size(0)


test_loss = (
    test_running_loss / total_test
)

test_accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision_fake = precision_score(
    all_labels,
    all_predictions,
    pos_label=0,
    zero_division=0
)

recall_fake = recall_score(
    all_labels,
    all_predictions,
    pos_label=0,
    zero_division=0
)

f1_fake = f1_score(
    all_labels,
    all_predictions,
    pos_label=0,
    zero_division=0
)


# ============================================================
# 22. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    all_labels,
    all_predictions,
    target_names=["fake", "real"],
    digits=2,
    zero_division=0
)

print("=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(
    f"Test Loss       : {test_loss:.6f}"
)

print(
    f"Test Accuracy   : {test_accuracy:.4f}"
)

print(
    f"Precision Fake  : {precision_fake:.4f}"
)

print(
    f"Recall Fake     : {recall_fake:.4f}"
)

print(
    f"F1 Fake         : {f1_fake:.4f}"
)

print()

print("Classification Report:")
print(report)


# ============================================================
# 23. SAVE CLASSIFICATION REPORT
# ============================================================

with open(
    RESULTS_DIR / "classification_report.txt",
    "w"
) as f:

    f.write(report)


# ============================================================
# 24. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(7, 6))

plt.imshow(cm)

plt.title("GRAVEX-42K Confusion Matrix")

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

plt.xticks(
    [0, 1],
    ["Fake", "Real"]
)

plt.yticks(
    [0, 1],
    ["Fake", "Real"]
)

for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# 25. FINAL METRICS JSON
# ============================================================

final_metrics = {
    "test_loss": test_loss,

    "test_accuracy": test_accuracy,

    "precision_fake": precision_fake,

    "recall_fake": recall_fake,

    "f1_fake": f1_fake,

    "best_epoch": best_checkpoint["best_epoch"],

    "best_validation_loss":
        best_checkpoint["best_validation_loss"],

    "class_to_idx":
        train_dataset.class_to_idx
}


with open(
    RESULTS_DIR / "final_metrics.json",
    "w"
) as f:

    json.dump(
        final_metrics,
        f,
        indent=4
    )


# ============================================================
# 26. FINAL MESSAGE
# ============================================================

print()
print("=" * 70)
print("ALL TRAINING OUTPUTS SAVED")
print("=" * 70)

print()
print("Model files:")
print(
    f"Best model      : {BEST_MODEL_PATH}"
)
print(
    f"Last checkpoint : {LAST_CHECKPOINT_PATH}"
)

print()

print("Results:")
print(
    f"Results folder  : {RESULTS_DIR}"
)

print()
print("Generated files:")

print("  - training_history.json")
print("  - final_metrics.json")
print("  - classification_report.txt")
print("  - accuracy_curve.png")
print("  - loss_curve.png")
print("  - confusion_matrix.png")

print()
print("=" * 70)
print("GRAVEX-42K TRAINING AND EVALUATION COMPLETE")
print("=" * 70)