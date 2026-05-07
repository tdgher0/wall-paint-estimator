import os
import cv2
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
    "datasets/merged/wall_masks"
)

# --------------------------------
# LOAD SAMPLE
# --------------------------------
image_name = os.listdir(image_dir)[0]

mask_name = image_name.replace(
    ".jpg",
    ".png"
)

image_path = os.path.join(
    image_dir,
    image_name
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

plt.title("Original Image")

plt.axis("off")

# Wall mask
plt.subplot(1, 2, 2)

plt.imshow(mask, cmap="gray")

plt.title("Binary Wall Mask")

plt.axis("off")

plt.tight_layout()

plt.show() 