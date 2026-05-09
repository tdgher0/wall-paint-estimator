from ultralytics import YOLO

from transformers import (
    SegformerImageProcessor,
    SegformerForSemanticSegmentation
)

from PIL import Image

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# LOAD IMAGE
# --------------------------------
image_path = "segmentation/test_images/room1.jpg"

image_cv = cv2.imread(image_path)

image_rgb = cv2.cvtColor(
    image_cv,
    cv2.COLOR_BGR2RGB
)

image_pil = Image.open(
    image_path
).convert("RGB")

# --------------------------------
# LOAD YOLO
# --------------------------------
yolo_model = YOLO("yolov8n.pt")

# --------------------------------
# LOAD SEGFORMER
# --------------------------------
processor = (
    SegformerImageProcessor
    .from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512"
    )
)

segformer_model = (
    SegformerForSemanticSegmentation
    .from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512"
    )
)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

segformer_model.to(device)

# --------------------------------
# REFERENCE OBJECTS
# --------------------------------
REFERENCE_OBJECTS = {

    "door": 210,
    "tv": 65,
    "chair": 90,
    "couch": 90,
    "dining table": 75,
    "bed": 60
}

# --------------------------------
# NON-PAINTABLE OBJECTS
# --------------------------------
NON_PAINTABLE = [

    "tv",
    "window",
    "couch",
    "chair",
    "bed",
    "door",
    "potted plant"
]

# --------------------------------
# YOLO DETECTION
# --------------------------------
results = yolo_model(image_cv)

best_scale = None

largest_area = 0

annotated = image_rgb.copy()

# --------------------------------
# SCALE ESTIMATION
# --------------------------------
for result in results:

    boxes = result.boxes

    for box in boxes:

        cls_id = int(box.cls[0])

        label = yolo_model.names[cls_id]

        confidence = float(box.conf[0])

        if confidence < 0.45:
            continue

        if label in REFERENCE_OBJECTS:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            box_area = (
                (x2 - x1)
                * (y2 - y1)
            )

            # Ignore tiny detections
            if box_area < 15000:
                continue

            pixel_height = y2 - y1

            real_height_cm = (
                REFERENCE_OBJECTS[label]
            )

            pixels_per_cm = (
                pixel_height
                / real_height_cm
            )

            # Keep largest object
            if box_area > largest_area:

                largest_area = box_area

                best_scale = pixels_per_cm

# --------------------------------
# FALLBACK SCALE
# --------------------------------
if best_scale is None:

    best_scale = 2.0

print("\n")

print("=" * 50)

print(
    f"FINAL SCALE: "
    f"{best_scale:.2f} px/cm"
)

print("=" * 50)

# --------------------------------
# SEGFORMER WALL MASK
# --------------------------------
inputs = processor(
    images=image_pil,
    return_tensors="pt"
).to(device)

with torch.no_grad():

    outputs = segformer_model(**inputs)

logits = outputs.logits

upsampled_logits = (
    torch.nn.functional.interpolate(
        logits,
        size=image_pil.size[::-1],
        mode="bilinear",
        align_corners=False,
    )
)

pred_seg = (
    upsampled_logits
    .argmax(dim=1)[0]
)

wall_mask = (
    pred_seg.cpu().numpy() == 0
)

# --------------------------------
# ADAPTIVE WALL COLOR EXTRACTION
# --------------------------------
hsv = cv2.cvtColor(
    image_cv,
    cv2.COLOR_BGR2HSV
)

h, w = hsv.shape[:2]

# Center wall sampling region
cx1 = int(w * 0.35)
cy1 = int(h * 0.30)

cx2 = int(w * 0.65)
cy2 = int(h * 0.65)

sample_region = hsv[
    cy1:cy2,
    cx1:cx2
]

mean_hsv = np.mean(
    sample_region.reshape(-1, 3),
    axis=0
)

h_mean, s_mean, v_mean = mean_hsv

# Wider adaptive range
lower = np.array([
    max(h_mean - 35, 0),
    max(s_mean - 120, 10),
    max(v_mean - 120, 10)
], dtype=np.uint8)

upper = np.array([
    min(h_mean + 35, 179),
    min(s_mean + 120, 255),
    min(v_mean + 120, 255)
], dtype=np.uint8)

color_mask = cv2.inRange(
    hsv,
    lower,
    upper
)

color_mask = (
    color_mask > 0
)

# --------------------------------
# COMBINE MASKS
# --------------------------------
combined_mask = (
    wall_mask & color_mask
)

# --------------------------------
# CLEAN MASK
# --------------------------------
kernel = np.ones(
    (15, 15),
    np.uint8
)

combined_mask = cv2.morphologyEx(
    combined_mask.astype(np.uint8),
    cv2.MORPH_CLOSE,
    kernel
)

combined_mask = cv2.morphologyEx(
    combined_mask,
    cv2.MORPH_OPEN,
    kernel
)

# --------------------------------
# REMOVE NON-PAINTABLE OBJECTS
# --------------------------------
paintable_mask = combined_mask.copy()

for result in results:

    boxes = result.boxes

    for box in boxes:

        cls_id = int(box.cls[0])

        label = yolo_model.names[cls_id]

        confidence = float(box.conf[0])

        if confidence < 0.45:
            continue

        if label in NON_PAINTABLE:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            # Smaller removal padding
            pad_x = int((x2 - x1) * 0.15)

            pad_y = int((y2 - y1) * 0.15)

            rx1 = x1 + pad_x
            ry1 = y1 + pad_y

            rx2 = x2 - pad_x
            ry2 = y2 - pad_y

            paintable_mask[
                ry1:ry2,
                rx1:rx2
            ] = 0

            # Draw removed object
            cv2.rectangle(
                annotated,
                (rx1, ry1),
                (rx2, ry2),
                (255, 0, 0),
                2
            )

# --------------------------------
# FIND LARGEST WALL CONTOUR
# --------------------------------
contours, _ = cv2.findContours(
    paintable_mask.astype(np.uint8),
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if len(contours) == 0:

    raise Exception(
        "No wall contour detected"
    )

largest_contour = max(
    contours,
    key=cv2.contourArea
)

# --------------------------------
# WALL BOUNDING RECTANGLE
# --------------------------------
x, y, w, h = cv2.boundingRect(
    largest_contour
)

wall_width_pixels = w

wall_height_pixels = h

# --------------------------------
# DRAW WALL RECTANGLE
# --------------------------------
cv2.rectangle(
    annotated,
    (x, y),
    (x + w, y + h),
    (0, 255, 0),
    3
)

# --------------------------------
# REAL DIMENSIONS
# --------------------------------
wall_width_cm = (
    wall_width_pixels
    / best_scale
)

wall_height_cm = (
    wall_height_pixels
    / best_scale
)

wall_width_m = (
    wall_width_cm / 100
)

wall_height_m = (
    wall_height_cm / 100
)

# --------------------------------
# AREA CALCULATION
# --------------------------------
paintable_pixels = np.sum(
    paintable_mask
)

wall_pixels = np.sum(
    combined_mask
)

paintable_area_ratio = (
    paintable_pixels
    / wall_pixels
)

wall_area = (
    wall_width_m
    * wall_height_m
)

paintable_area = (
    wall_area
    * paintable_area_ratio
)

paint_required = (
    paintable_area / 10
)

# --------------------------------
# RESULTS
# --------------------------------
print("\n")

print("=" * 50)

print("PAINTABLE WALL ESTIMATION")

print("=" * 50)

print(
    f"Wall Width : "
    f"{wall_width_m:.2f} meters"
)

print(
    f"Wall Height: "
    f"{wall_height_m:.2f} meters"
)

print(
    f"Total Wall Area : "
    f"{wall_area:.2f} sq.m"
)

print(
    f"Paintable Area : "
    f"{paintable_area:.2f} sq.m"
)

print(
    f"Estimated Paint Required : "
    f"{paint_required:.2f} liters"
)

print("=" * 50)

# --------------------------------
# EXTRACT WALL
# --------------------------------
extracted = image_rgb.copy()

extracted[
    paintable_mask == 0
] = 0

# --------------------------------
# DISPLAY RESULTS
# --------------------------------
plt.figure(figsize=(18, 6))

# Original
plt.subplot(1, 3, 1)

plt.imshow(annotated)

plt.title("Original + Geometry")

plt.axis("off")

# Mask
plt.subplot(1, 3, 2)

plt.imshow(
    paintable_mask,
    cmap="gray"
)

plt.title("Paintable Mask")

plt.axis("off")

# Final Wall
plt.subplot(1, 3, 3)

plt.imshow(extracted)

plt.title("Final Paintable Wall")

plt.axis("off")

plt.savefig(
    "outputs/paintable_wall_estimation.png"
)

print(
    "\nPaintable wall result saved in outputs/"
) 