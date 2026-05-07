from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from PIL import Image
import torch
import numpy as np
import cv2

# -----------------------------
# LOAD SEGFORMER
# -----------------------------
processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

segformer = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

segformer.to(device)

# -----------------------------
# LOAD IMAGE
# -----------------------------
image_path = "segmentation/test_images/room1.jpg"

image = Image.open(image_path).convert("RGB")

# -----------------------------
# WALL SEGMENTATION
# -----------------------------
inputs = processor(images=image, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = segformer(**inputs)

logits = outputs.logits

upsampled_logits = torch.nn.functional.interpolate(
    logits,
    size=image.size[::-1],
    mode="bilinear",
    align_corners=False,
)

pred_seg = upsampled_logits.argmax(dim=1)[0]

wall_mask = (pred_seg.cpu().numpy() == 0)

# -----------------------------
# WALL PIXEL ANALYSIS
# -----------------------------
wall_pixels = np.sum(wall_mask)

total_pixels = wall_mask.shape[0] * wall_mask.shape[1]

wall_percentage = (wall_pixels / total_pixels) * 100

# -----------------------------
# LOAD MIDAS
# -----------------------------
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")

midas.to(device)
midas.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

transform = midas_transforms.small_transform

# -----------------------------
# DEPTH ESTIMATION
# -----------------------------
img_cv = cv2.imread(image_path)
img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

input_batch = transform(img_cv).to(device)

with torch.no_grad():
    prediction = midas(input_batch)

    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=img_cv.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

depth_map = prediction.cpu().numpy()

# Normalize depth
depth_min = depth_map.min()
depth_max = depth_map.max()

normalized_depth = (depth_map - depth_min) / (depth_max - depth_min)

# -----------------------------
# WALL DEPTH ANALYSIS
# -----------------------------
wall_depth_values = normalized_depth[wall_mask]

average_wall_depth = np.mean(wall_depth_values)

# -----------------------------
# APPROXIMATE AREA SCORE
# -----------------------------
area_score = wall_percentage * average_wall_depth

# -----------------------------
# PAINT ESTIMATION
# -----------------------------
estimated_paint_liters = area_score / 10

# -----------------------------
# RESULTS
# -----------------------------
print("\n========== WALL ESTIMATION ==========")

print(f"Wall Pixels       : {wall_pixels}")
print(f"Wall Coverage     : {wall_percentage:.2f}%")
print(f"Average Wall Depth: {average_wall_depth:.4f}")

print(f"\nEstimated Area Score : {area_score:.2f}")

print(f"Estimated Paint Required : {estimated_paint_liters:.2f} liters") 