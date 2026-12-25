import hashlib
from pathlib import Path
from collections import defaultdict

# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = Path("deepfake_dataset_15k_final")

SPLITS = {
    "Train": DATASET_DIR / "Train",
    "Validation": DATASET_DIR / "Validation",
    "Test": DATASET_DIR / "Test"
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}

# ============================================================
# CHECK DATASET FOLDER
# ============================================================

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found:\n{DATASET_DIR.resolve()}"
    )

print("=" * 70)
print("DEEPFAKE DATASET - DUPLICATE / LEAKAGE CHECK")
print("=" * 70)

# ============================================================
# SHA-256 FUNCTION
# ============================================================

def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        while True:

            data = file.read(1024 * 1024)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


# ============================================================
# COLLECT IMAGE FILES
# ============================================================

print("\nCollecting image files...")

all_images = []

for split_name, split_path in SPLITS.items():

    for label in ["Real", "Fake"]:

        folder = split_path / label

        if not folder.exists():

            print(
                f"[WARNING] Folder not found: {folder}"
            )

            continue

        images = [
            file
            for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(
            f"{split_name}/{label}: "
            f"{len(images):,} images"
        )

        for image in images:

            all_images.append(
                (split_name, label, image)
            )

print(
    f"\nTotal images found: "
    f"{len(all_images):,}"
)

# ============================================================
# CALCULATE HASHES
# ============================================================

print("\n" + "-" * 70)
print("Calculating SHA-256 hashes...")
print("-" * 70)

hash_records = defaultdict(list)

for index, (split, label, image_path) in enumerate(
    all_images,
    start=1
):

    image_hash = calculate_hash(image_path)

    hash_records[image_hash].append(
        (split, label, image_path)
    )

    if index % 1000 == 0:

        print(
            f"Processed: "
            f"{index:,}/{len(all_images):,}"
        )

# ============================================================
# FIND DUPLICATES
# ============================================================

print("\n" + "=" * 70)
print("EXACT DUPLICATE ANALYSIS")
print("=" * 70)

duplicate_groups = [
    records
    for records in hash_records.values()
    if len(records) > 1
]

print(
    f"\nDuplicate groups found: "
    f"{len(duplicate_groups):,}"
)

# ============================================================
# CROSS-SPLIT DUPLICATES
# ============================================================

cross_split_duplicates = []

for records in duplicate_groups:

    splits_found = set(
        record[0]
        for record in records
    )

    if len(splits_found) > 1:

        cross_split_duplicates.append(
            records
        )

print(
    f"Cross-split duplicate groups: "
    f"{len(cross_split_duplicates):,}"
)

# ============================================================
# DISPLAY DUPLICATES
# ============================================================

if cross_split_duplicates:

    print("\nWARNING: Potential data leakage detected!")
    print(
        "\nThe following images appear in more than "
        "one dataset split:\n"
    )

    for group_number, records in enumerate(
        cross_split_duplicates[:20],
        start=1
    ):

        print(
            f"\nDuplicate Group {group_number}:"
        )

        for split, label, path in records:

            print(
                f"  {split}/{label}: "
                f"{path}"
            )

        if group_number >= 20:

            print(
                "\nOnly the first 20 groups are shown."
            )

            break

else:

    print(
        "\n[OK] No exact duplicates were found "
        "across Train, Validation and Test."
    )

# ============================================================
# SAME-SPLIT DUPLICATES
# ============================================================

same_split_duplicates = []

for records in duplicate_groups:

    splits_found = set(
        record[0]
        for record in records
    )

    if len(splits_found) == 1:

        same_split_duplicates.append(
            records
        )

print(
    f"\nDuplicate groups within the same split: "
    f"{len(same_split_duplicates):,}"
)

# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE CHECK SUMMARY")
print("=" * 70)

print(
    f"\nTotal images checked: "
    f"{len(all_images):,}"
)

print(
    f"Unique image hashes: "
    f"{len(hash_records):,}"
)

print(
    f"Exact duplicate groups: "
    f"{len(duplicate_groups):,}"
)

print(
    f"Cross-split duplicate groups: "
    f"{len(cross_split_duplicates):,}"
)

if len(cross_split_duplicates) == 0:

    print(
        "\nRESULT: [PASS]"
    )

    print(
        "No exact duplicate files were found "
        "across Train/Validation/Test."
    )

else:

    print(
        "\nRESULT: [WARNING]"
    )

    print(
        "Exact duplicates exist across dataset splits."
    )

print("\nDone.")