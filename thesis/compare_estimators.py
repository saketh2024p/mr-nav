
import csv
from pathlib import Path

import numpy as np
import torch

from thesis.estimate_dynamics import estimate_dynamics

from thesis.gru_estimator import (
    TrajectoryDataset,
    GRUDynamicsEstimator,
    DATA_PATH,
    OBSERVATION_COUNTS
)


# ==========================================
# Configuration
# ==========================================

RESULT_DIR = Path("thesis/results")

MODEL_PATH = RESULT_DIR / "T07c_gru.pt"

EPISODE_PATH = (
    RESULT_DIR / "T07a_episodes.csv"
)

OUTPUT_PATH = (
    RESULT_DIR / "T07d_estimator_comparison.csv"
)

if OUTPUT_PATH.exists():

    raise FileExistsError(
        "T07d results already exist."
    )


LOWER_BOUNDS = np.array([
    0.5, -1.0, -1.0
])

UPPER_BOUNDS = np.array([
    1.5, 1.0, 1.0
])

PRIOR_MEAN = np.array([
    1.0, 0.0, 0.0
])

PRIOR_STD = (
    UPPER_BOUNDS - LOWER_BOUNDS
) / np.sqrt(12)

NOISE_STD = 0.4

ERROR_THRESHOLDS = np.array([
    0.1, 0.1, 0.1
])


METHODS = [
    "Constant",
    "Least squares",
    "Clipped LS",
    "Prior-regularized LS",
    "GRU"
]


# ==========================================
# Load held-out test episodes
# ==========================================

with open(EPISODE_PATH, newline="") as file:

    metadata = list(csv.DictReader(file))


test_episode_ids = {

    int(row["episode"])

    for row in metadata

    if row["split"] == "test"

}

assert len(test_episode_ids) == 25


dataset = TrajectoryDataset(

    DATA_PATH,

    split="test",

    observation_counts=OBSERVATION_COUNTS

)

assert len(dataset) > 0

assert {

    sample["episode"]

    for sample in dataset.samples

}.issubset(test_episode_ids)


# ==========================================
# Load trained GRU
# ==========================================

checkpoint = torch.load(

    MODEL_PATH,

    map_location="cpu",

    weights_only=True

)

model = GRUDynamicsEstimator()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

torch.set_num_threads(2)


# ==========================================
# Prior-regularized least squares
# ==========================================

def regularized_estimate(features):

    n = len(features)

    A = np.zeros((2 * n, 3))

    b = np.zeros(2 * n)


    # X-direction equations

    A[0::2, 0] = 2 * features[:, 0]
    A[0::2, 1] = 1

    b[0::2] = features[:, 2]


    # Y-direction equations

    A[1::2, 0] = 2 * features[:, 1]
    A[1::2, 2] = 1

    b[1::2] = features[:, 3]


    # Add prior information

    regularization = np.diag(

        NOISE_STD / PRIOR_STD

    )

    A_augmented = np.vstack((

        A,

        regularization

    ))

    b_augmented = np.concatenate((

        b,

        regularization @ PRIOR_MEAN

    ))


    estimate, _, _, _ = np.linalg.lstsq(

        A_augmented,

        b_augmented,

        rcond=None

    )

    return estimate


# ==========================================
# Compare estimators
# ==========================================

results = []

print("\nStarting T07d estimator comparison")

print("Test episodes:", len(test_episode_ids))

print("Test samples:", len(dataset))

print("GRU checkpoint epoch:", checkpoint["best_epoch"])


with torch.inference_mode():

    for sample in dataset.samples:

        n = sample["length"]

        features = sample["features"]

        actual = sample["target"].numpy()

        x = features.numpy().astype(float)


        # Recover original angular representation

        actions = np.arctan2(

            x[:, 0],

            x[:, 1]

        )

        velocities = x[:, 2:4]


        # Method 1: Constant prediction

        predictions = {

            "Constant": PRIOR_MEAN.copy()

        }


        # Methods 2 and 3: Least squares

        try:

            ls_prediction = estimate_dynamics(

                actions,

                velocities

            )

            predictions["Least squares"] = (
                ls_prediction
            )

            predictions["Clipped LS"] = np.clip(

                ls_prediction,

                LOWER_BOUNDS,

                UPPER_BOUNDS

            )

        except ValueError:

            predictions["Least squares"] = None

            predictions["Clipped LS"] = None


        # Method 4: Prior-regularized estimation

        predictions["Prior-regularized LS"] = (

            regularized_estimate(x)

        )


        # Method 5: Trained GRU

        gru_prediction = model(

            features.unsqueeze(0),

            torch.tensor([n])

        )[0].cpu().numpy()

        predictions["GRU"] = gru_prediction


        # Record evaluation results

        for method in METHODS:

            prediction = predictions[method]

            row = {

                "episode": sample["episode"],

                "observations": n,

                "observation_time": n * 0.1,

                "method": method,

                "true_k": float(actual[0]),

                "true_ux": float(actual[1]),

                "true_uy": float(actual[2]),

                "valid": 0,

                "estimated_k": "",

                "estimated_ux": "",

                "estimated_uy": "",

                "error_k": "",

                "error_ux": "",

                "error_uy": "",

                "joint_accuracy": 0

            }


            if (

                prediction is not None

                and np.isfinite(prediction).all()

            ):

                errors = np.abs(

                    prediction - actual

                )

                row.update({

                    "valid": 1,

                    "estimated_k": float(
                        prediction[0]
                    ),

                    "estimated_ux": float(
                        prediction[1]
                    ),

                    "estimated_uy": float(
                        prediction[2]
                    ),

                    "error_k": float(errors[0]),

                    "error_ux": float(errors[1]),

                    "error_uy": float(errors[2]),

                    "joint_accuracy": int(

                        np.all(
                            errors <= ERROR_THRESHOLDS
                        )

                    )

                })

            results.append(row)


# ==========================================
# Summarize comparison by observation time
# ==========================================

for n in OBSERVATION_COUNTS:

    print("\n" + "=" * 80)

    print(
        f"Observations: {n} | "
        f"Time: {n * 0.1:.1f}s"
    )

    eligible = sum(

        sample["length"] == n

        for sample in dataset.samples

    )

    print(
        f"Eligible episodes: "
        f"{eligible}/{len(test_episode_ids)}"
    )

    if eligible == 0:

        continue


    for method in METHODS:

        selected = [

            row for row in results

            if row["observations"] == n

            and row["method"] == method

        ]

        valid = [

            row for row in selected

            if row["valid"] == 1

        ]

        if not valid:

            print(f"{method}: No valid estimates")

            continue


        errors = np.array([

            [
                row["error_k"],
                row["error_ux"],
                row["error_uy"]
            ]

            for row in valid

        ])

        mae = errors.mean(axis=0)

        joint_count = sum(

            row["joint_accuracy"]

            for row in selected

        )

        joint_rate = (

            joint_count / eligible * 100

        )


        print(

            f"{method:22s} | "

            f"MAE k={mae[0]:.4f}, "

            f"ux={mae[1]:.4f}, "

            f"uy={mae[2]:.4f} | "

            f"Joint accuracy={joint_rate:6.2f}% | "

            f"Valid={len(valid)}/{eligible}"

        )


# ==========================================
# Save detailed results
# ==========================================

with open(

    OUTPUT_PATH, "x", newline=""

) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=results[0].keys()

    )

    writer.writeheader()

    writer.writerows(results)


print("\nComparison completed.")

print("Results saved to:", OUTPUT_PATH)
