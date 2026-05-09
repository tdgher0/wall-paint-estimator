import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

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
# CREATE OUTPUT DIRECTORY
# =========================================
os.makedirs(
    "outputs/results",
    exist_ok=True
)

# =========================================
# LOAD SEGMENTATION MODEL
# =========================================
segmentation_model = smp.Unet(

    encoder_name="resnet34",

    encoder_weights="imagenet",

    in_channels=3,

    classes=1
)

segmentation_model.load_state_dict(

    torch.load(

        "checkpoints/"
        "unet_wall_segmentation.pth",

        map_location=device
    )
)

segmentation_model.to(device)

segmentation_model.eval()

print("\nSegmentation model loaded.")

# =========================================
# LOAD MIDAS MODEL
# =========================================
midas = torch.hub.load(
    "intel-isl/MiDaS",
    "MiDaS_small"
)

midas.to(device)

midas.eval()

print("MiDaS model loaded.")

# =========================================
# MIDAS TRANSFORMS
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
    "demo_images/living_room_demo.png"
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
# SEGMENTATION PREPROCESS
# =========================================
seg_image = cv2.resize(
    image_rgb,
    (256, 256)
)

seg_image = seg_image / 255.0

seg_tensor = torch.from_numpy(
    np.ascontiguousarray(seg_image)
).float().permute(2, 0, 1)

seg_tensor = seg_tensor.unsqueeze(0)

seg_tensor = seg_tensor.to(device)

# =========================================
# WALL SEGMENTATION
# =========================================
with torch.no_grad():

    seg_output = segmentation_model(
        seg_tensor
    )

    seg_output = torch.sigmoid(
        seg_output
    )

wall_mask = (
    seg_output.squeeze()
    .cpu()
    .numpy()
)

wall_mask = (
    wall_mask > 0.5
).astype(np.uint8)

# =========================================
# RESIZE MASK TO ORIGINAL SIZE
# =========================================
wall_mask = cv2.resize(

    wall_mask,

    (
        image_rgb.shape[1],
        image_rgb.shape[0]
    )
)

# =========================================
# DEPTH ESTIMATION
# =========================================
input_batch = transform(
    image_rgb
).to(device)

with torch.no_grad():

    prediction = midas(
        input_batch
    )

    prediction = torch.nn.functional.interpolate(

        prediction.unsqueeze(1),

        size=image_rgb.shape[:2],

        mode="bicubic",

        align_corners=False

    ).squeeze()

depth_map = (
    prediction
    .cpu()
    .numpy()
)

# =========================================
# DISPLAY RESULTS
# =========================================
plt.figure(figsize=(18, 6))

# -----------------------------------------
# INPUT IMAGE
# -----------------------------------------
plt.subplot(1, 3, 1)

plt.imshow(image_rgb)

plt.title("Input Image")

plt.axis("off")

# -----------------------------------------
# WALL MASK
# -----------------------------------------
plt.subplot(1, 3, 2)

plt.imshow(
    wall_mask,
    cmap="gray"
)

plt.title("Predicted Wall Mask")

plt.axis("off")

# -----------------------------------------
# DEPTH MAP
# -----------------------------------------
plt.subplot(1, 3, 3)

plt.imshow(
    depth_map,
    cmap="plasma"
)

plt.title("Depth Map")

plt.axis("off")

plt.tight_layout()

# =========================================
# SAVE RESULTS
# =========================================
plt.savefig(
    "outputs/results/final_pipeline_results.png"
)

print(
    "\nResults saved to outputs/results/"
)

plt.show() 