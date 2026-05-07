import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# PATHS
# --------------------------------
image_dir = (
    "datasets/ade20k/"
    "ADEChallengeData2016/"
    "images/training"
)

mask_dir = (
    "datasets/ade20k/"
    "ADEChallengeData2016/"
    "annotations/training"
)

# --------------------------------
# LOAD SAMPLE IMAGE
# --------------------------------
image_name = os.listdir(image_dir)[0]

image_path = os.path.join(
    image_dir,
    image_name
)

mask_name = image_name.replace(
    ".jpg",
    ".png"
)

mask_path = os.path.join(
    mask_dir,
    mask_name
)

# --------------------------------
# READ IMAGE
# --------------------------------
image = cv2.imread(image_path)

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

# --------------------------------
# READ MASK
# --------------------------------
mask = cv2.imread(
    mask_path,
    cv2.IMREAD_GRAYSCALE
)

# --------------------------------
# DISPLAY
# --------------------------------
plt.figure(figsize=(14, 6))

# Original image
plt.subplot(1, 2, 1)

plt.imshow(image_rgb)

plt.title("ADE20K Image")

plt.axis("off")

# Segmentation mask
plt.subplot(1, 2, 2)

plt.imshow(mask, cmap="nipy_spectral")

plt.title("Segmentation Mask")

plt.axis("off")

plt.tight_layout()

plt.show()

# --------------------------------
# PRINT LABELS
# --------------------------------
unique_classes = np.unique(mask)

print("\nUnique Class IDs:\n")

print(unique_classes) 