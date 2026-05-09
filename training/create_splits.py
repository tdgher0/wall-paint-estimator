import os
import random


# =========================================
# RANDOM SEED
# =========================================
random.seed(42)


# =========================================
# PATHS
# =========================================
IMAGE_DIR = (
    "datasets/ade20k/"
    "ADEChallengeData2016/"
    "images/training"
)

MASK_DIR = (
    "datasets/merged/wall_masks"
)

TRAIN_FILE = (
    "datasets/train.txt"
)

VAL_FILE = (
    "datasets/val.txt"
)


# =========================================
# LOAD VALID IMAGE-MASK PAIRS
# =========================================
all_images = sorted(
    os.listdir(IMAGE_DIR)
)

valid_images = []

for image_name in all_images:

    mask_name = image_name.replace(
        ".jpg",
        ".png"
    )

    mask_path = os.path.join(
        MASK_DIR,
        mask_name
    )

    if os.path.exists(mask_path):

        valid_images.append(
            image_name
        )


# =========================================
# SHUFFLE DATASET
# =========================================
random.shuffle(valid_images)


# =========================================
# TRAIN / VALIDATION SPLIT
# =========================================
split_index = int(
    0.8 * len(valid_images)
)

train_images = valid_images[:split_index]

val_images = valid_images[split_index:]


# =========================================
# SAVE TRAIN FILE
# =========================================
with open(TRAIN_FILE, "w") as file:

    for image_name in train_images:

        file.write(
            image_name + "\n"
        )


# =========================================
# SAVE VALIDATION FILE
# =========================================
with open(VAL_FILE, "w") as file:

    for image_name in val_images:

        file.write(
            image_name + "\n"
        )


# =========================================
# SUMMARY
# =========================================
print("\nDataset Split Completed.")

print(
    f"Train Samples: "
    f"{len(train_images)}"
)

print(
    f"Validation Samples: "
    f"{len(val_images)}"
) 