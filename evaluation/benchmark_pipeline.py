import os
import cv2
import time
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
# OUTPUT DIRECTORY
# =========================================
output_dir = (
    "outputs/evaluation"
)

os.makedirs(
    output_dir,
    exist_ok=True
)

# =========================================
# LOAD TEST IMAGE
# =========================================
image_path = (
    "demo_images/"
    "living_room_demo.png"
)

image_bgr = cv2.imread(
    image_path
)

# =========================================
# VALIDATE IMAGE
# =========================================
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
        map_location=device
    )
)

segmentation_model.to(device)

segmentation_model.eval()

print("\nSegmentation model loaded.")

# =========================================
# LOAD YOLO
# =========================================
yolo_model = YOLO(
    "yolov8n.pt"
)

print("YOLO model loaded.")

# =========================================
# LOAD MIDAS
# =========================================
midas = torch.hub.load(

    "intel-isl/MiDaS",

    "MiDaS_small"
)

midas.to(device)

midas.eval()

midas_transforms = torch.hub.load(

    "intel-isl/MiDaS",

    "transforms"
)

transform = (
    midas_transforms.small_transform
)

print("MiDaS model loaded.")

# =========================================
# WARMUP RUNS
# =========================================
print("\nRunning warmup...")

for _ in range(3):

    dummy_input = transform(
        image_rgb
    ).to(device)

    with torch.no_grad():

        _ = midas(dummy_input)

        _ = yolo_model(
            image_path,
            verbose=False
        )

print("Warmup complete.")

# =========================================
# BENCHMARK STORAGE
# =========================================
segmentation_times = []

yolo_times = []

depth_times = []

total_times = []

# =========================================
# NUMBER OF RUNS
# =========================================
num_runs = 20

print(
    f"\nRunning benchmark for "
    f"{num_runs} iterations...\n"
)

# =========================================
# BENCHMARK LOOP
# =========================================
for i in range(num_runs):

    total_start = time.time()

    # =====================================
    # SEGMENTATION
    # =====================================
    seg_start = time.time()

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

    segmentation_time = (
        time.time() - seg_start
    )

    segmentation_times.append(
        segmentation_time
    )

    # =====================================
    # YOLO DETECTION
    # =====================================
    yolo_start = time.time()

    results = yolo_model(
        image_path,
        verbose=False
    )

    yolo_time = (
        time.time() - yolo_start
    )

    yolo_times.append(
        yolo_time
    )

    # =====================================
    # DEPTH ESTIMATION
    # =====================================
    depth_start = time.time()

    midas_input = transform(
        image_rgb
    ).to(device)

    with torch.no_grad():

        prediction = midas(
            midas_input
        )

        prediction = torch.nn.functional.interpolate(

            prediction.unsqueeze(1),

            size=image_rgb.shape[:2],

            mode="bicubic",

            align_corners=False
        ).squeeze()

    depth_time = (
        time.time() - depth_start
    )

    depth_times.append(
        depth_time
    )

    # =====================================
    # TOTAL TIME
    # =====================================
    total_time = (
        time.time() - total_start
    )

    total_times.append(
        total_time
    )

# =========================================
# AVERAGE RESULTS
# =========================================
avg_segmentation = np.mean(
    segmentation_times
)

avg_yolo = np.mean(
    yolo_times
)

avg_depth = np.mean(
    depth_times
)

avg_total = np.mean(
    total_times
)

fps = 1 / avg_total

# =========================================
# OUTPUT RESULTS
# =========================================
print(
    "\n========== PIPELINE BENCHMARK =========="
)

print(
    f"\nAverage Segmentation Time:"
)

print(
    f"{avg_segmentation:.4f} sec"
)

print(
    f"\nAverage YOLO Detection Time:"
)

print(
    f"{avg_yolo:.4f} sec"
)

print(
    f"\nAverage Depth Estimation Time:"
)

print(
    f"{avg_depth:.4f} sec"
)

print(
    f"\nAverage Total Pipeline Time:"
)

print(
    f"{avg_total:.4f} sec"
)

print(
    f"\nEstimated FPS:"
)

print(
    f"{fps:.2f}"
)

print(
    "\n========================================"
)

# =========================================
# SAVE RESULTS
# =========================================
results_path = (
    f"{output_dir}/benchmark_results.txt"
)

with open(
    results_path,
    "w"
) as f:

    f.write(
        "========== PIPELINE BENCHMARK ==========\n\n"
    )

    f.write(
        f"Average Segmentation Time: "
        f"{avg_segmentation:.4f} sec\n"
    )

    f.write(
        f"Average YOLO Detection Time: "
        f"{avg_yolo:.4f} sec\n"
    )

    f.write(
        f"Average Depth Estimation Time: "
        f"{avg_depth:.4f} sec\n"
    )

    f.write(
        f"Average Total Pipeline Time: "
        f"{avg_total:.4f} sec\n"
    )

    f.write(
        f"Estimated FPS: "
        f"{fps:.2f}\n"
    )

print(
    f"\nResults saved to:"
)

print(
    results_path
)

# =========================================
# VISUALIZATION
# =========================================
stages = [

    "Segmentation",

    "YOLO",

    "Depth",

    "Total"
]

times = [

    avg_segmentation,

    avg_yolo,

    avg_depth,

    avg_total
]

plt.figure(figsize=(8, 5))

plt.bar(
    stages,
    times
)

plt.ylabel(
    "Time (seconds)"
)

plt.title(
    "Pipeline Benchmark Results"
)

plt.tight_layout()

# =========================================
# SAVE GRAPH
# =========================================
graph_path = (
    f"{output_dir}/benchmark_graph.png"
)

plt.savefig(
    graph_path
)

print(
    f"\nBenchmark graph saved to:"
)

print(
    graph_path
)

plt.show() 