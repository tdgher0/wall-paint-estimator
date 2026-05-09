import subprocess
import sys
import time

# =========================================
# CURRENT PYTHON EXECUTABLE
# =========================================
python_executable = sys.executable

# =========================================
# PRODUCTION PIPELINE SCRIPTS
# =========================================
scripts = [

    # -------------------------------------
    # PAINTABLE AREA PIPELINE
    # -------------------------------------
    "inference/paintable_area_pipeline.py",

    # -------------------------------------
    # REAL-WORLD AREA ESTIMATION
    # -------------------------------------
    "estimation/real_world_area_estimation.py",

    # -------------------------------------
    # PAINT COST ESTIMATION
    # -------------------------------------
    "estimation/paint_cost_estimator.py"
]

# =========================================
# START
# =========================================
print(
    "\n========== RUNNING COMPLETE PIPELINE =========="
)

start_time = time.time()

# =========================================
# EXECUTE SCRIPTS
# =========================================
for script in scripts:

    print(f"\nRunning: {script}")

    result = subprocess.run(

        [python_executable, script],

        text=True
    )

    # -------------------------------------
    # STOP IF ERROR
    # -------------------------------------
    if result.returncode != 0:

        print(
            f"\nERROR in {script}"
        )

        sys.exit(1)

    print(
        f"Completed: {script}"
    )

# =========================================
# END
# =========================================
end_time = time.time()

print("\n===============================================")

print(
    "ALL PIPELINES EXECUTED SUCCESSFULLY"
)

print(
    f"Total Execution Time: "
    f"{end_time - start_time:.2f} sec"
)

print("===============================================") 