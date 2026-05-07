from transformers import SegformerImageProcessor
from transformers import SegformerForSemanticSegmentation

from PIL import Image

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt

# -----------------------------
# LOAD MODEL
# -----------------------------
processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)

# -----------------------------
# LOAD IMAGE
# -----------------------------
image_path = "segmentation/test_images/room1.jpg"

image_pil = Image.open(image_path).convert("RGB")

image_cv = cv2.imread(image_path)

# -----------------------------
# SEGFORMER INFERENCE
# -----------------------------
inputs = processor(
    images=image_pil,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits

upsampled_logits = torch.nn.functional.interpolate(
    logits,
    size=image_pil.size[::-1],
    mode="bilinear",
    align_corners=False,
)

pred_seg = upsampled_logits.argmax(dim=1)[0]

# ADE20K wall class
wall_mask = (pred_seg.cpu().numpy() == 0)

# -----------------------------
# HSV COLOR FILTER
# -----------------------------
hsv = cv2.cvtColor(
    image_cv,
    cv2.COLOR_BGR2HSV
)

# Orange wall range
lower = np.array([5, 80, 80])
upper = np.array([25, 255, 255])

color_mask = cv2.inRange(
    hsv,
    lower,
    upper
)

color_mask = (color_mask > 0)

# -----------------------------
# COMBINE MASKS
# -----------------------------
combined_mask = wall_mask & color_mask

# -----------------------------
# CLEAN MASK
# -----------------------------
kernel = np.ones((7, 7), np.uint8)

combined_mask = cv2.morphologyEx(
    combined_mask.astype(np.uint8),
    cv2.MORPH_CLOSE,
    kernel
)

# -----------------------------
# EXTRACT WALL
# -----------------------------
extracted = image_cv.copy()

extracted[combined_mask == 0] = 0

# -----------------------------
# WALL STATS
# -----------------------------
wall_pixels = np.sum(combined_mask)

total_pixels = (
    combined_mask.shape[0]
    * combined_mask.shape[1]
)

coverage = (
    wall_pixels / total_pixels
) * 100

print(f"\nWall Coverage: {coverage:.2f}%")

# -----------------------------
# DISPLAY
# -----------------------------
plt.figure(figsize=(18, 6))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(
    image_cv,
    cv2.COLOR_BGR2RGB
))
plt.title("Original")

plt.subplot(1, 3, 2)
plt.imshow(combined_mask, cmap="gray")
plt.title("Hybrid Mask")

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(
    extracted,
    cv2.COLOR_BGR2RGB
))
plt.title("Final Wall Extraction")

plt.savefig(
    "outputs/hybrid_wall_segmentation.png"
)

print(
    "Hybrid segmentation saved in outputs/"
) 