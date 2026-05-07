from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# -----------------------------
# LOAD YOLOv8 MODEL
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# LOAD IMAGE
# -----------------------------
image_path = "segmentation/test_images/room1.jpg"

image = cv2.imread(image_path)

# -----------------------------
# RUN DETECTION
# -----------------------------
results = model(image)

# COCO class id for door does NOT exist directly
# We'll inspect detections manually

annotated = results[0].plot()

# Convert color
annotated_rgb = cv2.cvtColor(
    annotated,
    cv2.COLOR_BGR2RGB
)

# -----------------------------
# DISPLAY
# -----------------------------
plt.figure(figsize=(12, 8))

plt.imshow(annotated_rgb)

plt.title("YOLOv8 Detection")

plt.savefig("outputs/door_detection_result.png")

print("Detection result saved in outputs/")

# -----------------------------
# PRINT DETECTIONS
# -----------------------------
for box in results[0].boxes:
    cls_id = int(box.cls[0])

    class_name = model.names[cls_id]

    confidence = float(box.conf[0])

    print(f"{class_name} : {confidence:.2f}") 