import cv2
import numpy as np

# -----------------------------
# LOAD RECTIFIED WALL
# -----------------------------
image = cv2.imread("outputs/rectified_wall_only.jpg") 

height, width = image.shape[:2]

# -----------------------------
# ASSUMED SCALE
# -----------------------------
# Example:
# 100 pixels = 10 cm

pixels_per_cm = 10

# -----------------------------
# DIMENSION ESTIMATION
# -----------------------------
wall_width_cm = width / pixels_per_cm
wall_height_cm = height / pixels_per_cm

# Convert to meters
wall_width_m = wall_width_cm / 100
wall_height_m = wall_height_cm / 100

# Area
wall_area = wall_width_m * wall_height_m

# -----------------------------
# PAINT ESTIMATION
# -----------------------------
# 1 liter covers ~10 square meters

paint_required = wall_area / 10

# -----------------------------
# RESULTS
# -----------------------------
print("\n========== REAL DIMENSION ESTIMATION ==========")

print(f"Wall Width  : {wall_width_m:.2f} meters")
print(f"Wall Height : {wall_height_m:.2f} meters")

print(f"Wall Area   : {wall_area:.2f} sq. meters")

print(f"Estimated Paint Required : {paint_required:.2f} liters") 