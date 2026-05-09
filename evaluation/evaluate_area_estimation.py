import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (

    mean_absolute_error,

    mean_squared_error
)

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
# SAMPLE TEST DATA
# =========================================
# Replace later with real measurements
# collected manually from test scenes

ground_truth_areas = np.array([

    70,
    85,
    120,
    95,
    60,
    110,
    78,
    150,
    130,
    90
])

predicted_areas = np.array([

    72.65,
    80.20,
    125.40,
    91.30,
    58.70,
    116.50,
    75.10,
    145.80,
    137.20,
    87.90
])

# =========================================
# ABSOLUTE ERROR
# =========================================
absolute_errors = np.abs(

    ground_truth_areas
    -
    predicted_areas
)

# =========================================
# PERCENTAGE ERROR
# =========================================
percentage_errors = (

    absolute_errors

    /

    ground_truth_areas

) * 100

# =========================================
# MAE
# =========================================
mae = mean_absolute_error(

    ground_truth_areas,

    predicted_areas
)

# =========================================
# RMSE
# =========================================
rmse = np.sqrt(

    mean_squared_error(

        ground_truth_areas,

        predicted_areas
    )
)

# =========================================
# MEAN PERCENTAGE ERROR
# =========================================
mean_percentage_error = np.mean(
    percentage_errors
)

# =========================================
# AVERAGE ACCURACY
# =========================================
average_accuracy = (
    100 - mean_percentage_error
)

# =========================================
# OUTPUT
# =========================================
print(
    "\n========== AREA ESTIMATION RESULTS =========="
)

print(
    f"\nMean Absolute Error (MAE): "
    f"{mae:.2f} sq.ft"
)

print(
    f"Root Mean Squared Error (RMSE): "
    f"{rmse:.2f} sq.ft"
)

print(
    f"Mean Percentage Error: "
    f"{mean_percentage_error:.2f}%"
)

print(
    f"\nAverage Accuracy: "
    f"{average_accuracy:.2f}%"
)

print(
    "\n=============================================="
)

# =========================================
# SAVE RESULTS
# =========================================
results_path = (
    f"{output_dir}/area_estimation_results.txt"
)

with open(
    results_path,
    "w"
) as f:

    f.write(
        "========== AREA ESTIMATION RESULTS ==========\n\n"
    )

    f.write(
        f"Mean Absolute Error (MAE): "
        f"{mae:.2f} sq.ft\n"
    )

    f.write(
        f"Root Mean Squared Error (RMSE): "
        f"{rmse:.2f} sq.ft\n"
    )

    f.write(
        f"Mean Percentage Error: "
        f"{mean_percentage_error:.2f}%\n"
    )

    f.write(
        f"Average Accuracy: "
        f"{average_accuracy:.2f}%\n\n"
    )

    f.write(
        "========== SAMPLE ANALYSIS ==========\n\n"
    )

    for i in range(
        len(ground_truth_areas)
    ):

        f.write(

            f"Sample {i+1}:\n"

            f"Ground Truth: "
            f"{ground_truth_areas[i]:.2f} sq.ft\n"

            f"Predicted: "
            f"{predicted_areas[i]:.2f} sq.ft\n"

            f"Absolute Error: "
            f"{absolute_errors[i]:.2f}\n"

            f"Percentage Error: "
            f"{percentage_errors[i]:.2f}%\n\n"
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
samples = np.arange(
    1,
    len(ground_truth_areas) + 1
)

plt.figure(figsize=(10, 6))

plt.plot(

    samples,

    ground_truth_areas,

    marker="o",

    linewidth=2,

    label="Ground Truth"
)

plt.plot(

    samples,

    predicted_areas,

    marker="s",

    linewidth=2,

    label="Predicted"
)

plt.xlabel(
    "Test Samples"
)

plt.ylabel(
    "Area (sq.ft)"
)

plt.title(
    "Area Estimation Comparison"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

# =========================================
# SAVE GRAPH
# =========================================
graph_path = (
    f"{output_dir}/area_estimation_graph.png"
)

plt.savefig(
    graph_path
)

print(
    f"\nGraph saved to:"
)

print(
    graph_path
)

plt.show() 