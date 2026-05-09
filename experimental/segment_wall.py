from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from PIL import Image
import torch
import matplotlib.pyplot as plt
import numpy as np

# Load processor and model
processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

# GPU setup
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# Load image
image = Image.open("segmentation/test_images/room1.jpg").convert("RGB")

# Preprocess
inputs = processor(images=image, return_tensors="pt").to(device)

# Inference
with torch.no_grad():
    outputs = model(**inputs)

# Get logits
logits = outputs.logits

# Resize predictions
upsampled_logits = torch.nn.functional.interpolate(
    logits,
    size=image.size[::-1],
    mode="bilinear",
    align_corners=False,
)

# Predicted segmentation
pred_seg = upsampled_logits.argmax(dim=1)[0]

# ADE20K wall class
wall_mask = (pred_seg.cpu().numpy() == 0)

# Convert mask to uint8
mask_uint8 = (wall_mask * 255).astype(np.uint8)

# Create colored wall extraction
image_np = np.array(image)

segmented_wall = image_np.copy()
segmented_wall[mask_uint8 == 0] = 0

# Count wall pixels
wall_pixel_count = np.sum(wall_mask)

# Total pixels
total_pixels = wall_mask.shape[0] * wall_mask.shape[1]

# Percentage
wall_percentage = (wall_pixel_count / total_pixels) * 100

print(f"Wall Pixels: {wall_pixel_count}")
print(f"Total Pixels: {total_pixels}")
print(f"Wall Coverage: {wall_percentage:.2f}%") 

# Plot results
plt.figure(figsize=(18, 6))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")

plt.subplot(1, 3, 2)
plt.imshow(wall_mask, cmap="gray")
plt.title("Wall Mask")

plt.subplot(1, 3, 3)
plt.imshow(segmented_wall)
plt.title("Extracted Wall")

plt.savefig("outputs/wall_extraction_result.png")

print("Wall extraction saved in outputs/") 