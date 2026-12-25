import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = Path("deepfake_dataset_15k_final")

MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# IMAGE SETTINGS
# ============================================================

IMAGE_SIZE = 224


# ============================================================
# TRAINING SETTINGS
# ============================================================

BATCH_SIZE = 32

# Total number of epochs we want to train.
NUM_EPOCHS = 10

LEARNING_RATE = 1e-4

# IMPORTANT:
# 0 avoids the Windows multiprocessing/DataLoader problem.
NUM_WORKERS = 0


# ============================================================
# CHECKPOINT PATH
# ============================================================

BEST_MODEL_PATH = (
    MODEL_DIR /
    "efficientnet_b0_best.pth"
)


# ============================================================
# DEVICE
# ============================================================

print("=" * 70)
print("EFFICIENTNET-B0 DEEPFAKE CLASSIFIER")
print("=" * 70)

print("\nChecking device...")

if torch.cuda.is_available():

    DEVICE = torch.device("cuda")

    print("CUDA available: True")

    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}"
    )

else:

    DEVICE = torch.device("cpu")

    print("CUDA available: False")
    print("Using CPU")


# ============================================================
# DATASET PATH CHECK
# ============================================================

if not DATASET_DIR.exists():

    raise FileNotFoundError(
        f"\nDataset folder not found:\n"
        f"{DATASET_DIR.resolve()}"
    )


TRAIN_DIR = DATASET_DIR / "Train"
VAL_DIR = DATASET_DIR / "Validation"
TEST_DIR = DATASET_DIR / "Test"


for folder in [
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR
]:

    if not folder.exists():

        raise FileNotFoundError(
            f"\nRequired folder not found:\n"
            f"{folder.resolve()}"
        )


print("\nDataset:")
print(DATASET_DIR.resolve())


# ============================================================
# TRANSFORMS
# ============================================================

print("\nPreparing image transformations...")


train_transforms = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=5
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


val_test_transforms = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# LOAD DATASETS
# ============================================================

print("\n" + "-" * 70)
print("LOADING DATASETS")
print("-" * 70)


train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transforms
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_test_transforms
)

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=val_test_transforms
)


# ============================================================
# CLASS INFORMATION
# ============================================================

print("\nClass mapping:")
print(train_dataset.class_to_idx)

class_names = [
    class_name
    for class_name, index
    in sorted(
        train_dataset.class_to_idx.items(),
        key=lambda item: item[1]
    )
]

print("\nClass names:")
print(class_names)


# ============================================================
# DATASET COUNTS
# ============================================================

print("\nDataset sizes:")

print(
    f"Training:   {len(train_dataset):,}"
)

print(
    f"Validation: {len(val_dataset):,}"
)

print(
    f"Test:       {len(test_dataset):,}"
)

print(
    f"Total:      "
    f"{len(train_dataset) + len(val_dataset) + len(test_dataset):,}"
)


# ============================================================
# DATA LOADERS
# ============================================================

print("\nCreating DataLoaders...")


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# SANITY CHECK
# ============================================================

print("\n" + "-" * 70)
print("DATASET SANITY CHECK")
print("-" * 70)


images, labels = next(
    iter(train_loader)
)


print(
    f"Batch image shape: "
    f"{images.shape}"
)

print(
    f"Batch label shape: "
    f"{labels.shape}"
)

print(
    f"Image data type: "
    f"{images.dtype}"
)

print(
    f"Labels: "
    f"{labels[:10].tolist()}"
)


# ============================================================
# LOAD EFFICIENTNET-B0
# ============================================================

print("\n" + "-" * 70)
print("LOADING PRETRAINED EFFICIENTNET-B0")
print("-" * 70)


weights = (
    models.EfficientNet_B0_Weights.DEFAULT
)


model = models.efficientnet_b0(
    weights=weights
)


# ============================================================
# MODIFY CLASSIFIER
# ============================================================

in_features = (
    model.classifier[1].in_features
)


model.classifier[1] = nn.Linear(
    in_features,
    2
)


model = model.to(DEVICE)


print(
    "\nEfficientNet-B0 loaded successfully."
)

print(
    f"Final classifier: "
    f"{in_features} -> 2"
)


# ============================================================
# LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        _, predicted = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )


    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return (
        epoch_loss,
        epoch_accuracy
    )


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(
    model,
    loader,
    criterion,
    description="Validation"
):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        progress = tqdm(
            loader,
            desc=description,
            leave=False
        )

        for images, labels in progress:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            _, predicted = torch.max(
                outputs,
                1
            )

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predicted.cpu().numpy()
            )


    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return (
        epoch_loss,
        epoch_accuracy,
        all_labels,
        all_predictions
    )


# ============================================================
# TRAINING HISTORY
# ============================================================

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}


# ============================================================
# RESUME CHECKPOINT
# ============================================================

start_epoch = 1

best_val_loss = float("inf")

best_epoch = 0


print("\n" + "=" * 70)
print("CHECKING FOR EXISTING CHECKPOINT")
print("=" * 70)


if BEST_MODEL_PATH.exists():

    print(
        f"\nCheckpoint found:"
    )

    print(
        BEST_MODEL_PATH.resolve()
    )

    print(
        "\nLoading checkpoint..."
    )

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # Restore model
    # --------------------------------------------------------

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # --------------------------------------------------------
    # Restore optimizer
    # --------------------------------------------------------

    if "optimizer_state_dict" in checkpoint:

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    # --------------------------------------------------------
    # Restore scheduler
    # --------------------------------------------------------

    if "scheduler_state_dict" in checkpoint:

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    # --------------------------------------------------------
    # Restore epoch
    # --------------------------------------------------------

    previous_epoch = checkpoint.get(
        "epoch",
        0
    )

    start_epoch = previous_epoch + 1

    # --------------------------------------------------------
    # Restore validation loss
    # --------------------------------------------------------

    best_val_loss = checkpoint.get(
        "best_val_loss",
        checkpoint.get(
            "val_loss",
            float("inf")
        )
    )

    # --------------------------------------------------------
    # Restore best epoch
    # --------------------------------------------------------

    best_epoch = checkpoint.get(
        "best_epoch",
        previous_epoch
    )

    # --------------------------------------------------------
    # Restore history
    # --------------------------------------------------------

    saved_history = checkpoint.get(
        "history"
    )

    if saved_history is not None:

        history = saved_history

    print(
        "\n[OK] Checkpoint loaded."
    )

    print(
        f"Previous epoch completed: "
        f"{previous_epoch}"
    )

    print(
        f"Best epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    if start_epoch <= NUM_EPOCHS:

        print(
            f"\nResuming training from "
            f"Epoch {start_epoch}/{NUM_EPOCHS}"
        )

    else:

        print(
            "\nAll requested epochs have already "
            "been completed."
        )


else:

    print(
        "\nNo existing checkpoint found."
    )

    print(
        "Starting training from Epoch 1."
    )


# ============================================================
# TRAINING
# ============================================================

if start_epoch <= NUM_EPOCHS:

    print("\n" + "=" * 70)
    print("STARTING / RESUMING TRAINING")
    print("=" * 70)

    print(
        f"\nTotal epochs: "
        f"{NUM_EPOCHS}"
    )

    print(
        f"Starting epoch: "
        f"{start_epoch}"
    )

    print(
        f"Batch size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"Learning rate: "
        f"{optimizer.param_groups[0]['lr']}"
    )

    print(
        f"Device: "
        f"{DEVICE}"
    )


    training_start = time.time()


    for epoch in range(
        start_epoch,
        NUM_EPOCHS + 1
    ):

        print("\n" + "-" * 70)

        print(
            f"Epoch {epoch}/{NUM_EPOCHS}"
        )

        print("-" * 70)


        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        train_loss, train_accuracy = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )
        )


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        (
            val_loss,
            val_accuracy,
            _,
            _
        ) = evaluate(
            model,
            val_loader,
            criterion,
            description="Validation"
        )


        # ----------------------------------------------------
        # SCHEDULER
        # ----------------------------------------------------

        scheduler.step(
            val_loss
        )


        # ----------------------------------------------------
        # STORE HISTORY
        # ----------------------------------------------------

        history["train_loss"].append(
            train_loss
        )

        history["train_accuracy"].append(
            train_accuracy
        )

        history["val_loss"].append(
            val_loss
        )

        history["val_accuracy"].append(
            val_accuracy
        )


        # ----------------------------------------------------
        # PRINT METRICS
        # ----------------------------------------------------

        print(
            f"\nTrain Loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Train Accuracy: "
            f"{train_accuracy:.4f}"
        )

        print(
            f"Validation Loss: "
            f"{val_loss:.4f}"
        )

        print(
            f"Validation Accuracy: "
            f"{val_accuracy:.4f}"
        )


        # ----------------------------------------------------
        # CHECK WHETHER THIS IS BEST MODEL
        # ----------------------------------------------------

        is_best = (
            val_loss < best_val_loss
        )


        if is_best:

            best_val_loss = val_loss

            best_epoch = epoch

            print(
                "\n[OK] New best model found."
            )


        # ----------------------------------------------------
        # SAVE CHECKPOINT AFTER EVERY EPOCH
        # ----------------------------------------------------

        checkpoint_data = {

            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "val_loss":
                val_loss,

            "val_accuracy":
                val_accuracy,

            "best_val_loss":
                best_val_loss,

            "best_epoch":
                best_epoch,

            "class_to_idx":
                train_dataset.class_to_idx,

            "history":
                history
        }


        torch.save(
            checkpoint_data,
            BEST_MODEL_PATH
        )


        print(
            "\n[OK] Checkpoint saved."
        )

        print(
            f"Saved after Epoch {epoch}."
        )


        # ----------------------------------------------------
        # SAVE HISTORY SEPARATELY
        # ----------------------------------------------------

        history_path = (
            RESULTS_DIR /
            "training_history.json"
        )

        with open(
            history_path,
            "w"
        ) as file:

            json.dump(
                history,
                file,
                indent=4
            )


        # ----------------------------------------------------
        # CURRENT LEARNING RATE
        # ----------------------------------------------------

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        print(
            f"Current learning rate: "
            f"{current_lr:.8f}"
        )


    training_time = (
        time.time()
        - training_start
    )


    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"\nBest epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Training time for this run: "
        f"{training_time / 60:.2f} minutes"
    )


else:

    print(
        "\nTraining was already completed "
        "according to the checkpoint."
    )


# ============================================================
# SAVE FINAL TRAINING HISTORY
# ============================================================

history_path = (
    RESULTS_DIR /
    "training_history.json"
)

with open(
    history_path,
    "w"
) as file:

    json.dump(
        history,
        file,
        indent=4
    )


# ============================================================
# PLOT TRAINING HISTORY
# ============================================================

print("\n" + "-" * 70)
print("CREATING TRAINING GRAPHS")
print("-" * 70)


completed_epochs = len(
    history["train_loss"]
)

epochs_range = range(
    1,
    completed_epochs + 1
)


# ------------------------------------------------------------
# Accuracy curve
# ------------------------------------------------------------

plt.figure()

plt.plot(
    epochs_range,
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs_range,
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.title(
    "EfficientNet-B0 Accuracy"
)

plt.legend()

plt.grid()

plt.savefig(
    RESULTS_DIR /
    "accuracy_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ------------------------------------------------------------
# Loss curve
# ------------------------------------------------------------

plt.figure()

plt.plot(
    epochs_range,
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    epochs_range,
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Loss"
)

plt.title(
    "EfficientNet-B0 Loss"
)

plt.legend()

plt.grid()

plt.savefig(
    RESULTS_DIR /
    "loss_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "[OK] Training graphs saved."
)


# ============================================================
# LOAD BEST MODEL FOR TESTING
# ============================================================

print("\n" + "-" * 70)
print("LOADING BEST MODEL FOR FINAL TEST")
print("-" * 70)


if not BEST_MODEL_PATH.exists():

    raise FileNotFoundError(
        "\nBest model checkpoint was not found:\n"
        f"{BEST_MODEL_PATH.resolve()}"
    )


checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


print(
    "[OK] Best model loaded."
)

print(
    f"Best epoch: "
    f"{checkpoint.get('best_epoch', 'Unknown')}"
)

print(
    f"Best validation loss: "
    f"{checkpoint.get('best_val_loss', 'Unknown')}"
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)


(
    test_loss,
    test_accuracy,
    true_labels,
    predictions
) = evaluate(
    model,
    test_loader,
    criterion,
    description="Testing"
)


# ============================================================
# METRICS
# ============================================================

fake_class_index = (
    train_dataset.class_to_idx["Fake"]
)


precision = precision_score(
    true_labels,
    predictions,
    average="binary",
    pos_label=fake_class_index,
    zero_division=0
)


recall = recall_score(
    true_labels,
    predictions,
    average="binary",
    pos_label=fake_class_index,
    zero_division=0
)


f1 = f1_score(
    true_labels,
    predictions,
    average="binary",
    pos_label=fake_class_index,
    zero_division=0
)


accuracy = accuracy_score(
    true_labels,
    predictions
)


print(
    f"\nTest Loss: "
    f"{test_loss:.4f}"
)

print(
    f"Test Accuracy: "
    f"{accuracy:.4f}"
)

print(
    f"Precision: "
    f"{precision:.4f}"
)

print(
    f"Recall: "
    f"{recall:.4f}"
)

print(
    f"F1 Score: "
    f"{f1:.4f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "-" * 70)
print("CLASSIFICATION REPORT")
print("-" * 70)


report = classification_report(
    true_labels,
    predictions,
    target_names=class_names,
    zero_division=0
)


print(report)


report_path = (
    RESULTS_DIR /
    "classification_report.txt"
)


with open(
    report_path,
    "w"
) as file:

    file.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    true_labels,
    predictions
)


plt.figure()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.title(
    "EfficientNet-B0 Confusion Matrix"
)

plt.savefig(
    RESULTS_DIR /
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# SAVE FINAL METRICS
# ============================================================

final_metrics = {

    "test_loss":
        float(test_loss),

    "test_accuracy":
        float(accuracy),

    "precision_fake":
        float(precision),

    "recall_fake":
        float(recall),

    "f1_fake":
        float(f1),

    "best_epoch":
        int(
            checkpoint.get(
                "best_epoch",
                0
            )
        ),

    "best_validation_loss":
        float(
            checkpoint.get(
                "best_val_loss",
                checkpoint.get(
                    "val_loss",
                    0
                )
            )
        ),

    "class_to_idx":
        train_dataset.class_to_idx
}


metrics_path = (
    RESULTS_DIR /
    "final_metrics.json"
)


with open(
    metrics_path,
    "w"
) as file:

    json.dump(
        final_metrics,
        file,
        indent=4
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)


print(
    f"\nTest Accuracy : "
    f"{accuracy:.4f}"
)

print(
    f"Precision     : "
    f"{precision:.4f}"
)

print(
    f"Recall        : "
    f"{recall:.4f}"
)

print(
    f"F1 Score      : "
    f"{f1:.4f}"
)


print(
    "\nBest model:"
)

print(
    BEST_MODEL_PATH.resolve()
)


print(
    "\nResults saved in:"
)

print(
    RESULTS_DIR.resolve()
)


print(
    "\nImportant:"
)

print(
    "The checkpoint is saved after every completed epoch."
)

print(
    "If training is interrupted, running this script again "
    "will resume from the next epoch."
)

print("\nDone.")