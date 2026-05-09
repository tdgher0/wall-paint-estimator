import os
import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp

from tqdm import tqdm

from utils.metrics import (

    calculate_iou,

    calculate_dice,

    calculate_precision,

    calculate_recall,

    calculate_pixel_accuracy
)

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
output_dir = (
    "outputs/evaluation"
)

os.makedirs(
    output_dir,
    exist_ok=True
)

# =========================================
# MODEL
# =========================================
model = smp.Unet(

    encoder_name="resnet34",

    encoder_weights="imagenet",

    in_channels=3,

    classes=1
)

model.load_state_dict(

    torch.load(
        "checkpoints/"
        "unet_wall_segmentation.pth",
        map_location=device
    )
)

model.to(device)

model.eval()

print("\nSegmentation model loaded.")

# =========================================
# VALIDATION PATHS
# =========================================
image_dir = (
    "datasets/final_dataset/"
    "images/val"
)

mask_dir = (
    "datasets/final_dataset/"
    "masks/val"
)

image_files = sorted(
    os.listdir(image_dir)
)

print(
    f"\nTotal Validation Images: "
    f"{len(image_files)}"
)

# =========================================
# METRIC STORAGE
# =========================================
ious = []

dice_scores = []

precisions = []

recalls = []

pixel_accuracies = []

valid_samples = 0

# =========================================
# EVALUATION LOOP
# =========================================
print("\nEvaluating segmentation model...\n")

for image_name in tqdm(image_files):

    # =====================================
    # IMAGE PATH
    # =====================================
    image_path = os.path.join(
        image_dir,
        image_name
    )

    # =====================================
    # MASK PATH
    # =====================================
    mask_name = image_name.replace(
        ".jpg",
        ".png"
    )

    mask_path = os.path.join(
        mask_dir,
        mask_name
    )

    # =====================================
    # CHECK MASK
    # =====================================
    if not os.path.exists(mask_path):

        print(
            f"\nMask not found: "
            f"{mask_name}"
        )

        continue

    # =====================================
    # LOAD IMAGE
    # =====================================
    image = cv2.imread(
        image_path
    )

    if image is None:

        print(
            f"\nFailed to load image: "
            f"{image_name}"
        )

        continue

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    original_h, original_w = image.shape[:2]

    # =====================================
    # PREPROCESS IMAGE
    # =====================================
    resized_image = cv2.resize(
        image,
        (256, 256)
    )

    resized_image = (
        resized_image / 255.0
    )

    tensor = torch.from_numpy(
        np.ascontiguousarray(
            resized_image
        )
    ).float()

    tensor = tensor.permute(
        2,
        0,
        1
    )

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(device)

    # =====================================
    # PREDICTION
    # =====================================
    with torch.no_grad():

        output = model(
            tensor
        )

        output = torch.sigmoid(
            output
        )

    pred_mask = (
        output.squeeze()
        .cpu()
        .numpy()
    )

    pred_mask = (
        pred_mask > 0.5
    ).astype(np.uint8)

    pred_mask = cv2.resize(

        pred_mask,

        (original_w, original_h),

        interpolation=cv2.INTER_NEAREST
    )

    # =====================================
    # MORPHOLOGICAL CLEANUP
    # =====================================
    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    pred_mask = cv2.morphologyEx(

        pred_mask,

        cv2.MORPH_OPEN,

        kernel
    )

    pred_mask = cv2.morphologyEx(

        pred_mask,

        cv2.MORPH_CLOSE,

        kernel
    )

    # =====================================
    # LOAD TRUE MASK
    # =====================================
    true_mask = cv2.imread(

        mask_path,

        cv2.IMREAD_GRAYSCALE
    )

    if true_mask is None:

        print(
            f"\nFailed to load mask: "
            f"{mask_name}"
        )

        continue

    true_mask = (
        true_mask > 127
    ).astype(np.uint8)

    # =====================================
    # METRICS
    # =====================================
    iou = calculate_iou(
        pred_mask,
        true_mask
    )

    dice = calculate_dice(
        pred_mask,
        true_mask
    )

    precision = calculate_precision(
        pred_mask,
        true_mask
    )

    recall = calculate_recall(
        pred_mask,
        true_mask
    )

    pixel_accuracy = calculate_pixel_accuracy(
        pred_mask,
        true_mask
    )

    ious.append(iou)

    dice_scores.append(dice)

    precisions.append(precision)

    recalls.append(recall)

    pixel_accuracies.append(
        pixel_accuracy
    )

    valid_samples += 1

# =========================================
# FINAL RESULTS
# =========================================
mean_iou = np.mean(ious)

mean_dice = np.mean(
    dice_scores
)

mean_precision = np.mean(
    precisions
)

mean_recall = np.mean(
    recalls
)

mean_pixel_accuracy = np.mean(
    pixel_accuracies
)

print(
    "\n========== SEGMENTATION RESULTS =========="
)

print(
    f"\nValid Samples Evaluated: "
    f"{valid_samples}"
)

print(
    f"\nMean IoU: "
    f"{mean_iou:.4f}"
)

print(
    f"Mean Dice Score: "
    f"{mean_dice:.4f}"
)

print(
    f"Mean Precision: "
    f"{mean_precision:.4f}"
)

print(
    f"Mean Recall: "
    f"{mean_recall:.4f}"
)

print(
    f"Mean Pixel Accuracy: "
    f"{mean_pixel_accuracy:.4f}"
)

print(
    "\n=========================================="
)

# =========================================
# SAVE RESULTS
# =========================================
results_path = (
    f"{output_dir}/segmentation_results.txt"
)

with open(
    results_path,
    "w"
) as f:

    f.write(
        "========== SEGMENTATION RESULTS ==========\n\n"
    )

    f.write(
        f"Valid Samples Evaluated: "
        f"{valid_samples}\n\n"
    )

    f.write(
        f"Mean IoU: "
        f"{mean_iou:.4f}\n"
    )

    f.write(
        f"Mean Dice Score: "
        f"{mean_dice:.4f}\n"
    )

    f.write(
        f"Mean Precision: "
        f"{mean_precision:.4f}\n"
    )

    f.write(
        f"Mean Recall: "
        f"{mean_recall:.4f}\n"
    )

    f.write(
        f"Mean Pixel Accuracy: "
        f"{mean_pixel_accuracy:.4f}\n"
    )

print(
    f"\nResults saved to:"
)

print(
    results_path
) 