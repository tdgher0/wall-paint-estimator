import os
import cv2
import numpy as np
from tqdm import tqdm

# --------------------------------
# PATHS
# --------------------------------
mask_dir = (
    "datasets/ade20k/"
    "ADEChallengeData2016/"
    "annotations/training"
)

output_dir = (
    "datasets/merged/wall_masks"
)

os.makedirs(
    output_dir,
    exist_ok=True
)

# --------------------------------
# WALL CLASS ID
# --------------------------------
WALL_CLASS = 1

# --------------------------------
# PROCESS MASKS
# --------------------------------
mask_files = os.listdir(mask_dir)

print("\nGenerating binary wall masks...\n")

for mask_name in tqdm(mask_files[:5000]):

    mask_path = os.path.join(
        mask_dir,
        mask_name
    )

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        continue

    # Create binary wall mask
    wall_mask = np.where(
        mask == WALL_CLASS,
        255,
        0
    ).astype(np.uint8)

    output_path = os.path.join(
        output_dir,
        mask_name
    )

    cv2.imwrite(
        output_path,
        wall_mask
    )

print("\nDone.")
print(
    f"Wall masks saved in: {output_dir}"
) 