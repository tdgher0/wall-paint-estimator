import os
import sys
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

sys.path.append(
    os.path.abspath(".")
)

from training.wall_dataset import (
    WallSegmentationDataset
)

# --------------------------------
# DEVICE
# --------------------------------
device = torch.device(

    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device: {device}")

# --------------------------------
# LOAD MODEL
# --------------------------------
model = smp.Unet(

    encoder_name="resnet34",

    encoder_weights=None,

    in_channels=3,

    classes=1
)

model.load_state_dict(

    torch.load(
        "checkpoints/unet_wall_segmentation.pth"
    )
)

model = model.to(device)

model.eval()

print("\nModel loaded successfully.")

# --------------------------------
# LOAD DATASET
# --------------------------------
dataset = WallSegmentationDataset(

    image_dir=(
        "datasets/ade20k/"
        "ADEChallengeData2016/"
        "images/training"
    ),

    mask_dir=(
        "datasets/merged/wall_masks"
    ),

    image_size=512
)

# --------------------------------
# SAMPLE
# --------------------------------
image, true_mask = dataset[0]

input_tensor = image.unsqueeze(0).to(device)

# --------------------------------
# PREDICTION
# --------------------------------
with torch.no_grad():

    output = model(input_tensor)

    prediction = torch.sigmoid(
        output
    )

prediction = prediction.squeeze().cpu().numpy()

prediction = (
    prediction > 0.5
).astype(np.uint8)

# --------------------------------
# TO NUMPY
# --------------------------------
image = image.permute(
    1,
    2,
    0
).numpy()

true_mask = true_mask.squeeze().numpy()

# --------------------------------
# DISPLAY
# --------------------------------
plt.figure(figsize=(15, 5))

# Original image
plt.subplot(1, 3, 1)

plt.imshow(image)

plt.title("Input Image")

plt.axis("off")

# Ground truth
plt.subplot(1, 3, 2)

plt.imshow(
    true_mask,
    cmap="gray"
)

plt.title("Ground Truth")

plt.axis("off")

# Prediction
plt.subplot(1, 3, 3)

plt.imshow(
    prediction,
    cmap="gray"
)

plt.title("Predicted Mask")

plt.axis("off")

plt.tight_layout()

plt.show() 