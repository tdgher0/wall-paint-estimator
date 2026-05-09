import os
import json
import cv2
import easyocr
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
# LOAD OCR
# =========================================
reader = easyocr.Reader(

    ['en'],

    gpu=torch.cuda.is_available()
)

print("\nOCR model loaded.")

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

        map_location=device,
        weights_only=True
    )
)

segmentation_model.to(device)

segmentation_model.eval()

print("Segmentation model loaded.")

# =========================================
# LOAD YOLO
# =========================================
yolo_model = YOLO(
    "yolov8n.pt"
)

print("YOLO model loaded.")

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
# OBJECT REMOVAL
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
# OCR DETECTION
# =========================================
ocr_results = reader.readtext(
    image_bgr
)

paper_found = False

pixels_per_cm = None

annotated_image = image_rgb.copy()

# =========================================
# FIND A4 REFERENCE
# =========================================
for result in ocr_results:

    bbox = result[0]

    text = result[1]

    confidence = result[2]

    detected_text = text.strip().upper()

    if "A4" in detected_text:

        print("\nA4 Text Found.")

        # ---------------------------------
        # OCR BOX
        # ---------------------------------
        x_coords = [
            int(point[0])
            for point in bbox
        ]

        y_coords = [
            int(point[1])
            for point in bbox
        ]

        x1 = min(x_coords)
        y1 = min(y_coords)

        x2 = max(x_coords)
        y2 = max(y_coords)

        # ---------------------------------
        # EXPAND ROI
        # ---------------------------------
        padding = 80

        roi_x1 = max(
            0,
            x1 - padding
        )

        roi_y1 = max(
            0,
            y1 - padding
        )

        roi_x2 = min(
            width,
            x2 + padding
        )

        roi_y2 = min(
            height,
            y2 + padding
        )

        roi = image_bgr[
            roi_y1:roi_y2,
            roi_x1:roi_x2
        ]

        # ---------------------------------
        # PREPROCESS ROI
        # ---------------------------------
        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        _, thresh = cv2.threshold(

            blurred,

            180,

            255,

            cv2.THRESH_BINARY
        )

        # ---------------------------------
        # MORPHOLOGY
        # ---------------------------------
        thresh = cv2.morphologyEx(

            thresh,

            cv2.MORPH_CLOSE,

            kernel
        )

        # ---------------------------------
        # FIND CONTOURS
        # ---------------------------------
        contours, _ = cv2.findContours(

            thresh,

            cv2.RETR_EXTERNAL,

            cv2.CHAIN_APPROX_SIMPLE
        )

        best_contour = None

        largest_area = 0

        for contour in contours:

            area = cv2.contourArea(
                contour
            )

            if area < 500:
                continue

            perimeter = cv2.arcLength(
                contour,
                True
            )

            approx = cv2.approxPolyDP(

                contour,

                0.02 * perimeter,

                True
            )

            if len(approx) == 4:

                if area > largest_area:

                    largest_area = area

                    best_contour = approx

        # ---------------------------------
        # VALID PAPER
        # ---------------------------------
        if best_contour is not None:

            paper_found = True

            shifted_contour = (
                best_contour
                + [roi_x1, roi_y1]
            )

            cv2.drawContours(

                annotated_image,

                [shifted_contour],

                -1,

                (0, 255, 0),

                3
            )

            x, y, w, h = cv2.boundingRect(
                shifted_contour
            )

            print(
                f"\nPaper Width (pixels): {w}"
            )

            print(
                f"Paper Height (pixels): {h}"
            )

            # ---------------------------------
            # A4 DIMENSIONS
            # ---------------------------------
            real_width_cm = 21.0
            real_height_cm = 29.7

            pixel_per_cm_width = (
                w / real_width_cm
            )

            pixel_per_cm_height = (
                h / real_height_cm
            )

            pixels_per_cm = (
                pixel_per_cm_width
                + pixel_per_cm_height
            ) / 2

            print(
                f"\nPixels/cm: "
                f"{pixels_per_cm:.2f}"
            )

# =========================================
# FAILURE CASE
# =========================================
if not paper_found:

    raise Exception(
        "\nA4 paper not detected."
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
# PIXEL ANALYSIS
# =========================================
paintable_pixels = np.sum(
    paintable_mask
)

# =========================================
# REAL-WORLD AREA
# =========================================
pixel_area_cm2 = (
    1 / pixels_per_cm
) ** 2

real_area_cm2 = (
    paintable_pixels
    * pixel_area_cm2
)

real_area_m2 = (
    real_area_cm2 / 10000
)

real_area_sqft = (
    real_area_m2 * 10.764
)

# =========================================
# PAINT ESTIMATION
# =========================================
paint_required_litres = (
    real_area_m2 / 10
)

# =========================================
# OUTPUT
# =========================================
print(
    "\n========== FINAL ESTIMATION =========="
)

print(
    f"\nPaintable Pixels: "
    f"{paintable_pixels}"
)

print(
    f"Estimated Area:"
)

print(
    f"{real_area_m2:.2f} sq.m"
)

print(
    f"{real_area_sqft:.2f} sq.ft"
)

print(
    f"\nEstimated Paint Required:"
)

print(
    f"{paint_required_litres:.2f} litres"
)

print(
    "\n======================================"
)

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
# OUTPUT DIRECTORY
# =========================================
output_dir = (
    "outputs/results"
)

os.makedirs(

    output_dir,

    exist_ok=True
)

# =========================================
# SAVE OUTPUTS
# =========================================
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

cv2.imwrite(

    f"{output_dir}/a4_detection.png",

    cv2.cvtColor(
        annotated_image,
        cv2.COLOR_RGB2BGR
    )
)

# =========================================
# VISUALIZATION
# =========================================
plt.figure(figsize=(18, 6))

# -----------------------------------------
# INPUT IMAGE
# -----------------------------------------
plt.subplot(1, 3, 1)

plt.imshow(
    image_rgb
)

plt.title(
    "Input Image"
)

plt.axis("off")

# -----------------------------------------
# A4 DETECTION
# -----------------------------------------
plt.subplot(1, 3, 2)

plt.imshow(
    annotated_image
)

plt.title(
    "A4 Detection"
)

plt.axis("off")

# -----------------------------------------
# FINAL OVERLAY
# -----------------------------------------
plt.subplot(1, 3, 3)

plt.imshow(
    final_overlay
)

plt.title(
    "Paintable Area"
)

plt.axis("off")

plt.tight_layout()

plt.savefig(

    f"{output_dir}/final_estimation_dashboard.png"
)

plt.show()

# =========================================
# SAVE RESULTS
# =========================================
results = {

    "area_sqft": round(
        real_area_sqft,
        2
    ),

    "area_sqm": round(
        real_area_m2,
        2
    ),

    "paint_required_liters": round(
        paint_required_litres,
        2
    )
}

with open(

    f"{output_dir}/area_estimation.json",

    "w"

) as file:

    json.dump(
        results,
        file,
        indent=4
    )

print(
    "\nResults saved to:"
)

print(
    f"{output_dir}/area_estimation.json"
) 