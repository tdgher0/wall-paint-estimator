import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt

# Load MiDaS model
model_type = "MiDaS_small"

midas = torch.hub.load("intel-isl/MiDaS", model_type)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

midas.to(device)
midas.eval()

# Load transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

transform = midas_transforms.small_transform

# Load image
img = cv2.imread("segmentation/test_images/room1.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Transform input
input_batch = transform(img).to(device)

# Prediction
with torch.no_grad():
    prediction = midas(input_batch)

    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=img.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

depth_map = prediction.cpu().numpy()

# Normalize depth map
depth_min = depth_map.min()
depth_max = depth_map.max()

normalized_depth = (depth_map - depth_min) / (depth_max - depth_min)

# Average depth
avg_depth = np.mean(normalized_depth)

print(f"Average Depth: {avg_depth:.4f}") 

# Visualization
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original Image")

plt.subplot(1, 2, 2)
plt.imshow(depth_map, cmap="plasma")
plt.title("Depth Map")

plt.savefig("outputs/depth_estimation_result.png")

print("Depth estimation saved in outputs/") 