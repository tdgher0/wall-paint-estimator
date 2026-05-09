import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

from ultralytics import YOLO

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
OUTPUT_DIR = (
    "outputs/results"
)

os.makedirs(

    OUTPUT_DIR,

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
# LOAD YOLO MODEL
# =========================================
yolo_model = YOLO(
    "yolov8n.pt"
)

print("YOLO model loaded.")

# =========================================
# LOAD MIDAS MODEL
# =========================================
midas = torch.hub.load(

    "intel-isl/MiDaS",

    "MiDaS_small"
)

midas.to(device)

midas.eval()

midas_transforms = torch.hub.load(

    "intel-isl/MiDaS",

    "transforms"
)

transform = (
    midas_transforms.small_transform
)

print("MiDaS model loaded.")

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

        f"Image not found: "
        f"{IMAGE_PATH}"
    )

image_rgb = cv2.cvtColor(

    image_bgr,

    cv2.COLOR_BGR2RGB
)

height, width = image_rgb.shape[:2]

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

).float()

seg_tensor = seg_tensor.permute(
    2,
    0,
    1
)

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
# RESIZE WALL MASK
# =========================================
wall_mask = cv2.resize(

    wall_mask,

    (width, height),

    interpolation=cv2.INTER_NEAREST
)

# =========================================
# MORPHOLOGICAL CLEANUP
# =========================================
kernel = np.ones(
    (7, 7),
    np.uint8
)

wall_mask = cv2.morphologyEx(

    wall_mask,

    cv2.MORPH_OPEN,

    kernel
)

wall_mask = cv2.morphologyEx(

    wall_mask,

    cv2.MORPH_CLOSE,

    kernel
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

        size=(height, width),

        mode="bicubic",

        align_corners=False

    ).squeeze()

depth_map = (
    prediction
    .cpu()
    .numpy()
)

# =========================================
# NORMALIZE DEPTH
# =========================================
depth_map = cv2.normalize(

    depth_map,

    None,

    0,

    1,

    cv2.NORM_MINMAX
)

# =========================================
# WALL-ONLY DEPTH MAP
# =========================================
wall_depth_map = depth_map.copy()

wall_depth_map[
    wall_mask == 0
] = 0

# =========================================
# YOLO DETECTION
# =========================================
results = yolo_model(

    IMAGE_PATH,

    verbose=False
)

# =========================================
# CREATE OBJECT MASK
# =========================================
object_mask = np.zeros(

    (height, width),

    dtype=np.uint8
)

removable_objects = [

    "person",
    "chair",
    "couch",
    "tv",
    "potted plant",
    "dining table",
    "bed"
]

for box in results[0].boxes:

    cls_id = int(
        box.cls[0]
    )

    class_name = (
        yolo_model.names[cls_id]
    )

    confidence = float(
        box.conf[0]
    )

    if confidence < 0.4:
        continue

    if class_name in removable_objects:

        x1, y1, x2, y2 = map(

            int,

            box.xyxy[0]
        )

        cv2.rectangle(

            object_mask,

            (x1, y1),

            (x2, y2),

            1,

            -1
        )

# =========================================
# PAINTABLE MASK
# =========================================
paintable_mask = np.where(

    (wall_mask == 1)
    &
    (object_mask == 0),

    1,

    0

).astype(np.uint8)

# =========================================
# AREA ESTIMATION
# =========================================
paintable_pixels = np.sum(
    paintable_mask
)

total_pixels = (
    height * width
)

paintable_percentage = (

    paintable_pixels
    /
    total_pixels

) * 100

print(

    f"\nPaintable Area Coverage: "
    f"{paintable_percentage:.2f}%"
)

# =========================================
# FINAL OVERLAY
# =========================================
overlay = image_rgb.copy()

green_mask = np.zeros_like(
    image_rgb
)

green_mask[:] = [
    0,
    255,
    0
]

alpha = 0.45

blended = cv2.addWeighted(

    image_rgb,

    1 - alpha,

    green_mask,

    alpha,

    0
)

overlay[
    paintable_mask == 1
] = blended[
    paintable_mask == 1
]

# =========================================
# VISUALIZATION
# =========================================
fig, ax = plt.subplots(

    1,

    6,

    figsize=(30, 6)
)

# -----------------------------------------
# INPUT IMAGE
# -----------------------------------------
ax[0].imshow(
    image_rgb
)

ax[0].set_title(
    "Input Image"
)

ax[0].axis("off")

# -----------------------------------------
# WALL MASK
# -----------------------------------------
ax[1].imshow(

    wall_mask,

    cmap="gray"
)

ax[1].set_title(
    "Wall Mask"
)

ax[1].axis("off")

# -----------------------------------------
# DEPTH MAP
# -----------------------------------------
ax[2].imshow(

    wall_depth_map,

    cmap="plasma"
)

ax[2].set_title(
    "Wall Depth Map"
)

ax[2].axis("off")

# -----------------------------------------
# OBJECT MASK
# -----------------------------------------
ax[3].imshow(

    object_mask,

    cmap="gray"
)

ax[3].set_title(
    "Object Mask"
)

ax[3].axis("off")

# -----------------------------------------
# PAINTABLE AREA
# -----------------------------------------
ax[4].imshow(

    paintable_mask,

    cmap="gray"
)

ax[4].set_title(
    "Paintable Area"
)

ax[4].axis("off")

# -----------------------------------------
# FINAL OVERLAY
# -----------------------------------------
ax[5].imshow(
    overlay
)

ax[5].set_title(
    "Final Overlay"
)

ax[5].axis("off")

# =========================================
# SAVE RESULTS
# =========================================
plt.tight_layout()

plt.savefig(

    f"{OUTPUT_DIR}/"
    "paintable_area_pipeline.png"
)

print(
    "\nResults saved to outputs/results/"
)

plt.show() 