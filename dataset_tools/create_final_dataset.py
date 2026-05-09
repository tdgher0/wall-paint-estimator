import os
import random
import shutil

from tqdm import tqdm

# =========================================
# CONFIGURATION
# =========================================
IMAGE_DIR = (
    "datasets/ade20k/"
    "ADEChallengeData2016/"
    "images/training"
)

MASK_DIR = (
    "datasets/merged/"
    "wall_masks"
)

FINAL_DATASET_DIR = (
    "datasets/final_dataset"
)

TRAIN_SPLIT = 0.8

RANDOM_SEED = 42

SUPPORTED_IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png"
)

# =========================================
# OUTPUT DIRECTORIES
# =========================================
OUTPUT_IMAGE_TRAIN = os.path.join(
    FINAL_DATASET_DIR,
    "images/train"
)

OUTPUT_IMAGE_VAL = os.path.join(
    FINAL_DATASET_DIR,
    "images/val"
)

OUTPUT_MASK_TRAIN = os.path.join(
    FINAL_DATASET_DIR,
    "masks/train"
)

OUTPUT_MASK_VAL = os.path.join(
    FINAL_DATASET_DIR,
    "masks/val"
)

# =========================================
# CREATE DIRECTORIES
# =========================================
output_directories = [

    OUTPUT_IMAGE_TRAIN,
    OUTPUT_IMAGE_VAL,
    OUTPUT_MASK_TRAIN,
    OUTPUT_MASK_VAL
]

for directory in output_directories:

    os.makedirs(
        directory,
        exist_ok=True
    )

# =========================================
# LOAD MASK FILES
# =========================================
mask_files = [

    file_name

    for file_name in os.listdir(MASK_DIR)

    if file_name.lower().endswith(
        ".png"
    )
]

mask_files = sorted(mask_files)

valid_files = []

# =========================================
# VALIDATE IMAGE-MASK PAIRS
# =========================================
print("\n=========================================")
print("CHECKING VALID IMAGE-MASK PAIRS")
print("=========================================")

for mask_name in tqdm(mask_files):

    image_name = (
        mask_name.replace(
            ".png",
            ".jpg"
        )
    )

    image_path = os.path.join(
        IMAGE_DIR,
        image_name
    )

    mask_path = os.path.join(
        MASK_DIR,
        mask_name
    )

    if (

        os.path.exists(image_path)
        and
        os.path.exists(mask_path)

    ):

        valid_files.append(

            (
                image_name,
                mask_name
            )
        )

print(
    f"\nTotal Valid Pairs: "
    f"{len(valid_files)}"
)

# =========================================
# SHUFFLE
# =========================================
random.seed(
    RANDOM_SEED
)

random.shuffle(
    valid_files
)

# =========================================
# TRAIN-VALIDATION SPLIT
# =========================================
split_index = int(

    TRAIN_SPLIT
    * len(valid_files)
)

train_files = valid_files[
    :split_index
]

val_files = valid_files[
    split_index:
]

print(
    f"\nTrain Samples: "
    f"{len(train_files)}"
)

print(
    f"Validation Samples: "
    f"{len(val_files)}"
)

# =========================================
# COPY FUNCTION
# =========================================
def copy_files(

    file_list,

    image_output_dir,

    mask_output_dir
):

    copied_count = 0

    for image_name, mask_name in tqdm(file_list):

        # ---------------------------------
        # SOURCE PATHS
        # ---------------------------------
        src_image = os.path.join(
            IMAGE_DIR,
            image_name
        )

        src_mask = os.path.join(
            MASK_DIR,
            mask_name
        )

        # ---------------------------------
        # DESTINATION PATHS
        # ---------------------------------
        dst_image = os.path.join(
            image_output_dir,
            image_name
        )

        dst_mask = os.path.join(
            mask_output_dir,
            mask_name
        )

        # ---------------------------------
        # COPY IMAGE
        # ---------------------------------
        shutil.copy(
            src_image,
            dst_image
        )

        # ---------------------------------
        # COPY MASK
        # ---------------------------------
        shutil.copy(
            src_mask,
            dst_mask
        )

        copied_count += 1

    return copied_count

# =========================================
# COPY TRAIN FILES
# =========================================
print("\n=========================================")
print("COPYING TRAIN FILES")
print("=========================================")

train_count = copy_files(

    train_files,

    OUTPUT_IMAGE_TRAIN,

    OUTPUT_MASK_TRAIN
)

# =========================================
# COPY VALIDATION FILES
# =========================================
print("\n=========================================")
print("COPYING VALIDATION FILES")
print("=========================================")

val_count = copy_files(

    val_files,

    OUTPUT_IMAGE_VAL,

    OUTPUT_MASK_VAL
)

# =========================================
# FINAL SUMMARY
# =========================================
print("\n=========================================")
print("FINAL DATASET CREATION COMPLETE")
print("=========================================")

print(
    f"\nTraining Files Copied   : "
    f"{train_count}"
)

print(
    f"Validation Files Copied : "
    f"{val_count}"
)

print(
    f"\nFinal Dataset Location:"
)

print(
    FINAL_DATASET_DIR
)

print("\n=========================================") 