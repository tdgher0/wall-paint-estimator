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
# IMAGE PATH
# =========================================
image_path = (
    "demo_images/"
    "living_room_demo.png"
)

# =========================================
# LOAD IMAGE
# =========================================
image_bgr = cv2.imread(
    image_path
)

# =========================================
# VALIDATE IMAGE
# =========================================
if image_bgr is None:

    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )

image_rgb = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2RGB
)

height, width = image_rgb.shape[:2]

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
# LOAD YOLO
# =========================================
yolo_model = YOLO(
    "yolov8n.pt"
)

print("YOLO model loaded.")

# =========================================
# LOAD MIDAS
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
# WALL SEGMENTATION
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
# YOLO OBJECT DETECTION
# =========================================
results = yolo_model(
    image_path,
    verbose=False
)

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
# DEPTH ESTIMATION
# =========================================
midas_input = transform(
    image_rgb
).to(device)

with torch.no_grad():

    prediction = midas(
        midas_input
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
# NORMALIZE DEPTH MAP
# =========================================
depth_map = cv2.normalize(

    depth_map,

    None,

    0,

    255,

    cv2.NORM_MINMAX
)

depth_map = depth_map.astype(
    np.uint8
)

# =========================================
# PAINTABLE AREA
# =========================================
paintable_mask = np.where(

    (wall_mask == 1)
    &
    (object_mask == 0),

    1,

    0

).astype(np.uint8)

# =========================================
# OVERLAY
# =========================================
overlay = image_rgb.copy()

overlay[
    paintable_mask == 1
] = [0, 255, 0]

final_overlay = cv2.addWeighted(

    image_rgb,

    0.7,

    overlay,

    0.3,

    0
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
# SAVE RESULTS
# =========================================
cv2.imwrite(

    f"{output_dir}/wall_mask.png",

    wall_mask * 255
)

cv2.imwrite(

    f"{output_dir}/object_mask.png",

    object_mask * 255
)

cv2.imwrite(

    f"{output_dir}/depth_map.png",

    depth_map
)

cv2.imwrite(

    f"{output_dir}/paintable_mask.png",

    paintable_mask * 255
)

cv2.imwrite(

    f"{output_dir}/final_overlay.png",

    cv2.cvtColor(
        final_overlay,
        cv2.COLOR_RGB2BGR
    )
)

print(
    f"\nResults saved to:"
)

print(
    f"{output_dir}"
)

# =========================================
# DISPLAY GRID
# =========================================
fig, ax = plt.subplots(

    2,

    3,

    figsize=(18, 10)
)

# INPUT IMAGE
ax[0, 0].imshow(image_rgb)

ax[0, 0].set_title(
    "Input Image"
)

ax[0, 0].axis("off")

# WALL MASK
ax[0, 1].imshow(
    wall_mask,
    cmap="gray"
)

ax[0, 1].set_title(
    "Wall Segmentation"
)

ax[0, 1].axis("off")

# OBJECT MASK
ax[0, 2].imshow(
    object_mask,
    cmap="gray"
)

ax[0, 2].set_title(
    "Object Removal Mask"
)

ax[0, 2].axis("off")

# DEPTH MAP
ax[1, 0].imshow(
    depth_map,
    cmap="plasma"
)

ax[1, 0].set_title(
    "Depth Estimation"
)

ax[1, 0].axis("off")

# PAINTABLE MASK
ax[1, 1].imshow(
    paintable_mask,
    cmap="gray"
)

ax[1, 1].set_title(
    "Paintable Area"
)

ax[1, 1].axis("off")

# FINAL OVERLAY
ax[1, 2].imshow(
    final_overlay
)

ax[1, 2].set_title(
    "Final Estimation Overlay"
)

ax[1, 2].axis("off")

plt.tight_layout()

# =========================================
# SAVE DASHBOARD VISUALIZATION
# =========================================
plt.savefig(

    f"{output_dir}/dashboard_visualization.png"
)

plt.show() 