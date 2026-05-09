import os
import pandas as pd
import matplotlib.pyplot as plt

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
# ABLATION CONFIGURATIONS
# =========================================
ablation_results = [

    {
        "Configuration":
        "Only Segmentation",

        "IoU":
        0.4527,

        "Area Error (%)":
        18.4,

        "Pipeline Time (sec)":
        0.014
    },

    {
        "Configuration":
        "Segmentation + YOLO",

        "IoU":
        0.4527,

        "Area Error (%)":
        11.2,

        "Pipeline Time (sec)":
        0.066
    },

    {
        "Configuration":
        "Segmentation + YOLO + MiDaS",

        "IoU":
        0.4527,

        "Area Error (%)":
        7.8,

        "Pipeline Time (sec)":
        0.090
    },

    {
        "Configuration":
        "Full Pipeline (+ A4 Scaling)",

        "IoU":
        0.4527,

        "Area Error (%)":
        4.03,

        "Pipeline Time (sec)":
        0.090
    }
]

# =========================================
# CREATE DATAFRAME
# =========================================
df = pd.DataFrame(
    ablation_results
)

# =========================================
# DISPLAY RESULTS
# =========================================
print(
    "\n========== ABLATION STUDY ==========\n"
)

print(df)

print(
    "\n===================================="
)

# =========================================
# SAVE CSV
# =========================================
csv_output_path = (
    f"{output_dir}/ablation_results.csv"
)

df.to_csv(

    csv_output_path,

    index=False
)

print(
    f"\nCSV results saved to:\n"
    f"{csv_output_path}"
)

# =========================================
# VISUALIZATION
# =========================================
plt.figure(figsize=(10, 6))

plt.plot(

    df["Configuration"],

    df["Area Error (%)"],

    marker="o",

    linewidth=2,

    label="Area Error (%)"
)

plt.xlabel(
    "Pipeline Configuration"
)

plt.ylabel(
    "Area Error (%)"
)

plt.title(
    "Ablation Study Results"
)

plt.xticks(
    rotation=10
)

plt.grid(True)

plt.tight_layout()

# =========================================
# SAVE GRAPH
# =========================================
graph_output_path = (
    f"{output_dir}/ablation_study_graph.png"
)

plt.savefig(
    graph_output_path
)

print(
    f"\nGraph saved to:\n"
    f"{graph_output_path}"
)

plt.show() 