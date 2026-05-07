import os
import random

# --------------------------------
# PATHS
# --------------------------------
image_dir = (
    "datasets/ade20k/"
    "ADEChallengeData2016/"
    "images/training"
)

mask_dir = (
    "datasets/merged/wall_masks"
)

# --------------------------------
# OUTPUT FILES
# --------------------------------
train_file = (
    "datasets/train.txt"
)

val_file = (
    "datasets/val.txt"
)

# --------------------------------
# LOAD VALID SAMPLES
# --------------------------------
all_images = sorted(
    os.listdir(image_dir)
)

valid_images = []

for image_name in all_images:

    mask_name = image_name.replace(
        ".jpg",
        ".png"
    )

    mask_path = os.path.join(
        mask_dir,
        mask_name
    )

    if os.path.exists(mask_path):

        valid_images.append(
            image_name
        )

# --------------------------------
# SHUFFLE
# --------------------------------
random.shuffle(
    valid_images
)

# --------------------------------
# SPLIT
# --------------------------------
split_index = int(
    0.8 * len(valid_images)
)

train_images = valid_images[:split_index]

val_images = valid_images[split_index:]

# --------------------------------
# SAVE TRAIN
# --------------------------------
with open(
    train_file,
    "w"
) as f:

    for image_name in train_images:

        f.write(
            image_name + "\n"
        )

# --------------------------------
# SAVE VAL
# --------------------------------
with open(
    val_file,
    "w"
) as f:

    for image_name in val_images:

        f.write(
            image_name + "\n"
        )

print("\nDataset split completed.")

print(
    f"Train Samples: "
    f"{len(train_images)}"
)

print(
    f"Validation Samples: "
    f"{len(val_images)}"
) 