import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

# =========================================
# DEVICE
# =========================================
device = torch.device(

    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device: {device}")

# =========================================
# LOAD MIDAS MODEL
# =========================================
MODEL_TYPE = "MiDaS_small"

midas = torch.hub.load(

    "intel-isl/MiDaS",

    MODEL_TYPE
)

midas.to(device)

midas.eval()

print("\nMiDaS model loaded.")

# =========================================
# LOAD MIDAS TRANSFORMS
# =========================================
midas_transforms = torch.hub.load(

    "intel-isl/MiDaS",

    "transforms"
)

transform = (
    midas_transforms.small_transform
)

# =========================================
# INPUT IMAGE
# =========================================
IMAGE_PATH = (
    "demo_images/"
    "living_room_demo.png"
)

image_bgr = cv2.imread(
    IMAGE_PATH
)

# =========================================
# VALIDATE IMAGE
# =========================================
if image_bgr is None:

    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

image_rgb = cv2.cvtColor(

    image_bgr,

    cv2.COLOR_BGR2RGB
)

# =========================================
# DEPTH ESTIMATION FUNCTION
# =========================================
def estimate_depth(
    image,
    model,
    transform,
    device
):

    input_batch = transform(
        image
    ).to(device)

    with torch.no_grad():

        prediction = model(
            input_batch
        )

        prediction = (
            torch.nn.functional.interpolate(

                prediction.unsqueeze(1),

                size=image.shape[:2],

                mode="bicubic",

                align_corners=False
            )
            .squeeze()
        )

    depth_map = (
        prediction.cpu().numpy()
    )

    return depth_map

# =========================================
# NORMALIZATION FUNCTION
# =========================================
def normalize_depth(
    depth_map
):

    normalized = cv2.normalize(

        depth_map,

        None,

        0,

        1,

        cv2.NORM_MINMAX
    )

    return normalized

# =========================================
# ESTIMATE DEPTH
# =========================================
depth_map = estimate_depth(

    image_rgb,

    midas,

    transform,

    device
)

# =========================================
# NORMALIZE DEPTH
# =========================================
normalized_depth = normalize_depth(
    depth_map
)

# =========================================
# DEPTH STATISTICS
# =========================================
average_depth = np.mean(
    normalized_depth
)

print(
    f"\nAverage Depth: "
    f"{average_depth:.4f}"
)

# =========================================
# CREATE OUTPUT DIRECTORY
# =========================================
output_dir = (
    "outputs/results"
)

os.makedirs(

    output_dir,

    exist_ok=True
)

# =========================================
# SAVE DEPTH MAP
# =========================================
depth_visual = (
    normalized_depth * 255
).astype(np.uint8)

cv2.imwrite(

    f"{output_dir}/depth_map.png",

    depth_visual
)

print(
    f"\nDepth map saved to:"
)

print(
    f"{output_dir}/depth_map.png"
)

# =========================================
# VISUALIZATION
# =========================================
plt.figure(figsize=(14, 6))

# -----------------------------------------
# INPUT IMAGE
# -----------------------------------------
plt.subplot(1, 2, 1)

plt.imshow(
    image_rgb
)

plt.title(
    "Input Image"
)

plt.axis("off")

# -----------------------------------------
# DEPTH MAP
# -----------------------------------------
plt.subplot(1, 2, 2)

plt.imshow(

    normalized_depth,

    cmap="plasma"
)

plt.title(
    "Depth Estimation"
)

plt.axis("off")

plt.tight_layout()

# =========================================
# SAVE VISUALIZATION
# =========================================
plt.savefig(

    f"{output_dir}/depth_visualization.png"
)

print(
    f"\nVisualization saved to:"
)

print(
    f"{output_dir}/depth_visualization.png"
)

plt.show() 