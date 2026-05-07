import os
import sys
import torch

from torch.utils.data import DataLoader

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
# DATALOADER
# --------------------------------
dataloader = DataLoader(

    dataset,

    batch_size=4,

    shuffle=True,

    num_workers=0
)

# --------------------------------
# TEST ONE BATCH
# --------------------------------
images, masks = next(
    iter(dataloader)
)

print("\nBATCH IMAGE SHAPE:")
print(images.shape)

print("\nBATCH MASK SHAPE:")
print(masks.shape)

print("\nDEVICE AVAILABLE:")
print(torch.cuda.is_available()) 