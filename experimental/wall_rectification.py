import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("segmentation/test_images/room1.jpg")

original = image.copy()

# -----------------------------
# MANUAL WALL CORNERS
# -----------------------------
# Order:
# top-left
# top-right
# bottom-right
# bottom-left

src_points = np.float32([
    [170, 120],
    [630, 120],
    [630, 470],
    [170, 470]
]) 

# -----------------------------
# OUTPUT RECTANGLE SIZE
# -----------------------------
width = 3000
height = 2200

dst_points = np.float32([
    [0, 0],
    [width, 0],
    [width, height],
    [0, height]
])

# -----------------------------
# PERSPECTIVE TRANSFORM
# -----------------------------
matrix = cv2.getPerspectiveTransform(
    src_points,
    dst_points
)

warped = cv2.warpPerspective(
    original,
    matrix,
    (width, height)
)

cv2.imwrite(
    "outputs/rectified_wall_only.jpg",
    warped
) 

# Convert for plotting
original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)

# Draw selected corners
for point in src_points:
    x, y = point.astype(int)

    cv2.circle(
        original_rgb,
        (x, y),
        15,
        (255, 0, 0),
        -1
    )

# -----------------------------
# DISPLAY
# -----------------------------
plt.figure(figsize=(16, 6))

plt.subplot(1, 2, 1)
plt.imshow(original_rgb)
plt.title("Selected Wall Region")

plt.subplot(1, 2, 2)
plt.imshow(warped_rgb)
plt.title("Rectified Wall")

plt.savefig("outputs/wall_rectification.png")

print("Wall rectification saved in outputs/") 