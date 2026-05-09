import os
import cv2
import numpy as np
from tqdm import tqdm

# =========================================
# CONFIGURATION
# =========================================
MASK_DIR = (
    "datasets/ade20k/"
    "ADEChallengeData2016/"
    "annotations/training"
)

OUTPUT_DIR = (
    "datasets/merged/wall_masks"
)

# ADE20K wall class ID
WALL_CLASS_ID = 1

# Optional limit
# Set to None to process all masks
MAX_SAMPLES = 5000

# Supported mask extensions
SUPPORTED_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg"
)

# =========================================
# CREATE OUTPUT DIRECTORY
# =========================================
os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# =========================================
# LOAD MASK FILES
# =========================================
mask_files = [

    file_name

    for file_name in os.listdir(MASK_DIR)

    if file_name.lower().endswith(
        SUPPORTED_EXTENSIONS
    )
]

mask_files = sorted(mask_files)

# =========================================
# LIMIT SAMPLES
# =========================================
if MAX_SAMPLES is not None:

    mask_files = mask_files[:MAX_SAMPLES]

# =========================================
# START PROCESSING
# =========================================
print("\n=========================================")
print("GENERATING BINARY WALL MASKS")
print("=========================================")

print(
    f"\nTotal Masks Found: "
    f"{len(mask_files)}"
)

processed_count = 0
skipped_count = 0

# =========================================
# PROCESS LOOP
# =========================================
for mask_name in tqdm(mask_files):

    # -------------------------------------
    # INPUT PATH
    # -------------------------------------
    mask_path = os.path.join(
        MASK_DIR,
        mask_name
    )

    # -------------------------------------
    # READ MASK
    # -------------------------------------
    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    # -------------------------------------
    # VALIDATION
    # -------------------------------------
    if mask is None:

        skipped_count += 1

        print(
            f"\nSkipped invalid file: "
            f"{mask_name}"
        )

        continue

    # -------------------------------------
    # CREATE BINARY WALL MASK
    # -------------------------------------
    wall_mask = np.where(

        mask == WALL_CLASS_ID,

        255,

        0

    ).astype(np.uint8)

    # -------------------------------------
    # OUTPUT PATH
    # -------------------------------------
    output_path = os.path.join(
        OUTPUT_DIR,
        mask_name
    )

    # -------------------------------------
    # SAVE MASK
    # -------------------------------------
    cv2.imwrite(
        output_path,
        wall_mask
    )

    processed_count += 1

# =========================================
# FINAL SUMMARY
# =========================================
print("\n=========================================")
print("MASK GENERATION COMPLETE")
print("=========================================")

print(
    f"\nProcessed Masks : "
    f"{processed_count}"
)

print(
    f"Skipped Masks   : "
    f"{skipped_count}"
)

print(
    f"\nWall masks saved in:"
)

print(
    OUTPUT_DIR
)

print("\n=========================================") 