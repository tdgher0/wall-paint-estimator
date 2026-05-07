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

image_pil = Image.open(image_path).convert("RGB")

# --------------------------------
# LOAD YOLO MODEL
# --------------------------------
yolo_model = YOLO("yolov8n.pt")

# --------------------------------
# LOAD SEGFORMER
# --------------------------------
processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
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
# Heights in cm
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
# OBJECT DETECTION
# --------------------------------
results = yolo_model(image_cv)

best_scale = None

largest_area = 0

annotated = image_rgb.copy()

for result in results:

    boxes = result.boxes

    for box in boxes:

        cls_id = int(box.cls[0])

        label = yolo_model.names[cls_id]

        if label in REFERENCE_OBJECTS:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            box_area = (
                (x2 - x1)
                * (y2 - y1)
            )

            # Ignore tiny objects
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

            if box_area > largest_area:

                largest_area = box_area

                best_scale = pixels_per_cm

            # Draw detection
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            text = (
                f"{label}: "
                f"{pixels_per_cm:.2f} px/cm"
            )

            cv2.putText(
                annotated,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

# --------------------------------
# CHECK SCALE
# --------------------------------
if best_scale is None:

    raise Exception(
        "No reliable reference object found"
    )

print("=" * 50)

print(
    f"FINAL SCALE: "
    f"{best_scale:.2f} px/cm"
)

print("=" * 50)

# --------------------------------
# SEGFORMER INFERENCE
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

# ADE20K wall class
wall_mask = (
    pred_seg.cpu().numpy() == 0
)

# --------------------------------
# HSV COLOR FILTER
# --------------------------------
hsv = cv2.cvtColor(
    image_cv,
    cv2.COLOR_BGR2HSV
)

lower = np.array([5, 80, 80])

upper = np.array([25, 255, 255])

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

kernel = np.ones((7, 7), np.uint8)

combined_mask = cv2.morphologyEx(
    combined_mask.astype(np.uint8),
    cv2.MORPH_CLOSE,
    kernel
)

# --------------------------------
# EXTRACT WALL BOUNDING BOX
# --------------------------------
ys, xs = np.where(combined_mask > 0)

x_min = np.min(xs)
x_max = np.max(xs)

y_min = np.min(ys)
y_max = np.max(ys)

wall_width_pixels = (
    x_max - x_min
)

wall_height_pixels = (
    y_max - y_min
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

wall_area = (
    wall_width_m
    * wall_height_m
)

paint_required = (
    wall_area / 10
)

# --------------------------------
# DISPLAY RESULTS
# --------------------------------
print("\n")

print("=" * 50)

print("FINAL WALL ESTIMATION")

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
    f"Wall Area  : "
    f"{wall_area:.2f} sq.m"
)

print(
    f"Paint Required: "
    f"{paint_required:.2f} liters"
)

print("=" * 50)

# --------------------------------
# EXTRACT WALL
# --------------------------------
extracted = image_rgb.copy()

extracted[combined_mask == 0] = 0

# --------------------------------
# DISPLAY
# --------------------------------
plt.figure(figsize=(18, 6))

plt.subplot(1, 3, 1)

plt.imshow(image_rgb)

plt.title("Original")

plt.subplot(1, 3, 2)

plt.imshow(combined_mask, cmap="gray")

plt.title("Hybrid Wall Mask")

plt.subplot(1, 3, 3)

plt.imshow(extracted)

plt.title("Final Extracted Wall")

plt.savefig(
    "outputs/final_wall_estimation.png"
)

print(
    "\nFinal result saved in outputs/"
) 