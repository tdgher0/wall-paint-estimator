from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# LOAD IMAGE
# --------------------------------
image_path = "segmentation/test_images/room1.jpg"

image = cv2.imread(image_path)

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

# --------------------------------
# LOAD YOLO MODEL
# --------------------------------
model = YOLO("yolov8n.pt")

results = model(image)

# --------------------------------
# REFERENCE OBJECT DATABASE
# Heights in centimeters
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
# SCALE ESTIMATION
# --------------------------------
best_scale = None
largest_area = 0 

annotated = image_rgb.copy()

for result in results:

    boxes = result.boxes

    for box in boxes:

        cls_id = int(box.cls[0])

        label = model.names[cls_id]

        confidence = float(box.conf[0])

        if label in REFERENCE_OBJECTS:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            # ------------------------
            # FILTER SMALL OBJECTS
            # ------------------------
            box_area = (
                (x2 - x1)
                * (y2 - y1)
            )

            if box_area < 15000:
                continue

            # ------------------------
            # SCALE COMPUTATION
            # ------------------------
            pixel_height = y2 - y1

            real_height_cm = (
                REFERENCE_OBJECTS[label]
            )

            pixels_per_cm = (
                pixel_height / real_height_cm
            )

            if box_area > largest_area: 
                 largest_area = box_area 
                 best_scale = pixels_per_cm

            # ------------------------
            # DRAW BOUNDING BOX
            # ------------------------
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
                0.6,
                (255, 0, 0),
                2
            )

            # ------------------------
            # PRINT INFO
            # ------------------------
            print(
                f"{label} detected"
            )

            print(
                f"Pixel Height: {pixel_height}"
            )

            print(
                f"Estimated Scale: "
                f"{pixels_per_cm:.2f} px/cm\n"
            )

# --------------------------------
# FINAL SCALE
# --------------------------------
if best_scale is None:

    raise Exception(
        "No reliable reference object found"
    )

final_scale = best_scale 

print("=" * 40)

print(
    f"FINAL ESTIMATED SCALE: "
    f"{final_scale:.2f} px/cm"
)

print("=" * 40)

# --------------------------------
# DISPLAY
# --------------------------------
plt.figure(figsize=(12, 8))

plt.imshow(annotated)

plt.title(
    "Automatic Scale Calibration"
)

plt.axis("off")

plt.savefig(
    "outputs/auto_scale_calibration.png"
)

print(
    "\nCalibration result saved in outputs/"
) 