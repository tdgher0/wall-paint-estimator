import os
import cv2
import sys

sys.path.append(
    os.path.abspath(".")
)

from utils.visualization import (
    show_image_and_mask
) 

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
# SAMPLE FILE
# --------------------------------
image_name = os.listdir(image_dir)[0]

mask_name = image_name.replace(
    ".jpg",
    ".png"
)

# --------------------------------
# READ IMAGE
# --------------------------------
image_path = os.path.join(
    image_dir,
    image_name
)

image = cv2.imread(image_path)

image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

# --------------------------------
# READ MASK
# --------------------------------
mask_path = os.path.join(
    mask_dir,
    mask_name
)

mask = cv2.imread(
    mask_path,
    cv2.IMREAD_GRAYSCALE
)

# --------------------------------
# VISUALIZE
# --------------------------------
show_image_and_mask(
    image,
    mask,
    title="ADE20K Wall Segmentation"
) 