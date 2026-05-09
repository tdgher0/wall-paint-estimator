import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("segmentation/test_images/room1.jpg")

original = image.copy()

# Resize for easier processing
height, width = image.shape[:2]

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Blur
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Edge detection
edges = cv2.Canny(blur, 50, 150)

# Detect lines
lines = cv2.HoughLinesP(
    edges,
    1,
    np.pi / 180,
    threshold=100,
    minLineLength=200,
    maxLineGap=20
)

line_image = original.copy()

# Draw detected lines
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]

        cv2.line(
            line_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

# Convert for matplotlib
line_image_rgb = cv2.cvtColor(line_image, cv2.COLOR_BGR2RGB)
edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

# Plot results
plt.figure(figsize=(18, 6))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
plt.title("Original Image")

plt.subplot(1, 3, 2)
plt.imshow(edges_rgb)
plt.title("Edge Detection")

plt.subplot(1, 3, 3)
plt.imshow(line_image_rgb)
plt.title("Detected Lines")

plt.savefig("outputs/perspective_detection.png")

print("Perspective detection saved in outputs/") 