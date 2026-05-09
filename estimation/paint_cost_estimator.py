import os
import json

# =========================================
# RESULTS PATH
# =========================================
AREA_RESULTS_PATH = (
    "outputs/results/"
    "area_estimation.json"
)

# =========================================
# LOAD AREA ESTIMATION
# =========================================
if not os.path.exists(
    AREA_RESULTS_PATH
):

    raise FileNotFoundError(

        "\nArea estimation results not found.\n"
        "Run main.py or "
        "real_world_area_estimation.py first."
    )

with open(

    AREA_RESULTS_PATH,

    "r"

) as file:

    area_data = json.load(file)

wall_area_sqft = area_data[
    "area_sqft"
]

# =========================================
# PAINT DATABASE
# Coverage values:
# 1 litre covers approx sq.ft
# =========================================
paint_database = {

    "basic": {

        "coverage": 80,

        "paint_cost_per_litre": 180,

        "primer_cost_per_litre": 140,

        "putty_cost_per_sqft": 4,

        "labour_cost_per_sqft": 8
    },

    "premium": {

        "coverage": 100,

        "paint_cost_per_litre": 320,

        "primer_cost_per_litre": 220,

        "putty_cost_per_sqft": 7,

        "labour_cost_per_sqft": 15
    },

    "luxury": {

        "coverage": 120,

        "paint_cost_per_litre": 550,

        "primer_cost_per_litre": 350,

        "putty_cost_per_sqft": 10,

        "labour_cost_per_sqft": 25
    }
}

# =========================================
# COST ESTIMATION FUNCTION
# =========================================
def estimate_paint_cost(

    wall_area_sqft,

    number_of_coats=2,

    paint_type="premium"
):

    # -------------------------------------
    # VALIDATE PAINT TYPE
    # -------------------------------------
    if paint_type not in paint_database:

        raise ValueError(

            f"\nInvalid paint type: "
            f"{paint_type}"
        )

    # -------------------------------------
    # SELECT CONFIG
    # -------------------------------------
    config = paint_database[
        paint_type
    ]

    # -------------------------------------
    # EFFECTIVE AREA
    # -------------------------------------
    effective_area = (

        wall_area_sqft
        *
        number_of_coats
    )

    # -------------------------------------
    # PAINT REQUIRED
    # -------------------------------------
    paint_required = (

        effective_area
        /
        config["coverage"]
    )

    # -------------------------------------
    # PRIMER REQUIRED
    # -------------------------------------
    primer_required = (

        wall_area_sqft
        / 120
    )

    # -------------------------------------
    # COSTS
    # -------------------------------------
    paint_cost = (

        paint_required
        *
        config[
            "paint_cost_per_litre"
        ]
    )

    primer_cost = (

        primer_required
        *
        config[
            "primer_cost_per_litre"
        ]
    )

    putty_cost = (

        wall_area_sqft
        *
        config[
            "putty_cost_per_sqft"
        ]
    )

    labour_cost = (

        wall_area_sqft
        *
        config[
            "labour_cost_per_sqft"
        ]
    )

    # -------------------------------------
    # TOTAL COST
    # -------------------------------------
    total_cost = (

        paint_cost
        +
        primer_cost
        +
        putty_cost
        +
        labour_cost
    )

    # -------------------------------------
    # RETURN RESULTS
    # -------------------------------------
    results = {

        "wall_area_sqft":
        round(wall_area_sqft, 2),

        "paint_type":
        paint_type,

        "number_of_coats":
        number_of_coats,

        "paint_required_litres":
        round(paint_required, 2),

        "primer_required_litres":
        round(primer_required, 2),

        "paint_cost":
        round(paint_cost, 2),

        "primer_cost":
        round(primer_cost, 2),

        "putty_cost":
        round(putty_cost, 2),

        "labour_cost":
        round(labour_cost, 2),

        "total_cost":
        round(total_cost, 2)
    }

    return results

# =========================================
# MAIN EXECUTION
# =========================================
if __name__ == "__main__":

    # -------------------------------------
    # USER CONFIG
    # -------------------------------------
    number_of_coats = 2

    paint_type = "premium"

    # -------------------------------------
    # ESTIMATION
    # -------------------------------------
    results = estimate_paint_cost(

        wall_area_sqft,

        number_of_coats,

        paint_type
    )

    # =====================================
    # OUTPUT
    # =====================================
    print(
        "\n========== COST ESTIMATION =========="
    )

    print(
        f"\nWall Area: "
        f"{results['wall_area_sqft']:.2f} sq.ft"
    )

    print(
        f"Paint Type: "
        f"{results['paint_type']}"
    )

    print(
        f"Number of Coats: "
        f"{results['number_of_coats']}"
    )

    print(
        f"\nPaint Required: "
        f"{results['paint_required_litres']:.2f} litres"
    )

    print(
        f"Primer Required: "
        f"{results['primer_required_litres']:.2f} litres"
    )

    print(
        f"\nPaint Cost: "
        f"₹{results['paint_cost']:.2f}"
    )

    print(
        f"Primer Cost: "
        f"₹{results['primer_cost']:.2f}"
    )

    print(
        f"Putty Cost: "
        f"₹{results['putty_cost']:.2f}"
    )

    print(
        f"Labour Cost: "
        f"₹{results['labour_cost']:.2f}"
    )

    print(
        f"\nTOTAL ESTIMATED COST: "
        f"₹{results['total_cost']:.2f}"
    )

    print(
        "\n====================================="
    )

    # =====================================
    # SAVE RESULTS
    # =====================================
    output_dir = (
        "outputs/results"
    )

    os.makedirs(

        output_dir,

        exist_ok=True
    )

    output_path = (
        f"{output_dir}/cost_estimation.json"
    )

    with open(

        output_path,

        "w"

    ) as f:

        json.dump(

            results,

            f,

            indent=4
        )

    print(
        f"\nResults saved to:"
    )

    print(
        output_path
    ) 