import os
import sys

sys.path.append(
    os.path.abspath(".")
)

from training.wall_dataset import (
    WallSegmentationDataset
)

# --------------------------------
# DATASET
# --------------------------------
dataset = WallSegmentationDataset(

    image_dir=(
        "datasets/ade20k/"
        "ADEChallengeData2016/"
        "images/training"
    ),

    mask_dir=(
        "datasets/merged/wall_masks"
    ),

    image_size=512
)

# --------------------------------
# SAMPLE
# --------------------------------
image, mask = dataset[0]

print("\nIMAGE SHAPE:")
print(image.shape)

print("\nMASK SHAPE:")
print(mask.shape)

print("\nIMAGE TYPE:")
print(image.dtype)

print("\nMASK TYPE:")
print(mask.dtype) 