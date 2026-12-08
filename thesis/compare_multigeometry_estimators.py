
import csv

from pathlib import Path

import numpy as np
import torch

from thesis.online_estimator import (
    OnlineDynamicsEstimator
)

from thesis.online_gru_estimator import (
    OnlineGRUEstimator,
    DEFAULT_CHECKPOINT
)

from thesis.train_gru_multigeometry import (
    HORIZONS,
    DATA_DIR,
    MANIFEST_PATH,
    load_dataset,
    batch_iterator,
    collate,
    file_hash
)


OUTPUT_DIR = Path(
    "thesis/results/T09d_estimator_comparison"
)

METHODS = [
    "prior",
    "classical",
    "gru"
]

TOLERANCE = 0.1


# ==========================================
# Verify online GRU reset and update behavior
# ==========================================

@torch.no_grad()
def test_online_gru():

    estimator = OnlineGRUEstimator(3)

    assert not any(
        p.requires_grad
        for p in estimator.model.parameters()
    )

    assert not estimator.model.training

    assert torch.allclose(
        estimator.estimate(),
        estimator.prior.expand(3, 3)
    )

    angles = torch.tensor([
        0.3, -0.8, 1.2
    ])

    velocities = torch.tensor([
        [0.4, 1.5],
        [-1.0, 0.7],
        [1.3, -0.2]
    ])

    features = torch.cat(
        (
            angles.sin().unsqueeze(1),
            angles.cos().unsqueeze(1),
            velocities
        ),
        dim=1
    )

    # Verify both update interfaces

    reference = OnlineGRUEstimator(3)

    estimator.update(
        angles,
        velocities
    )

    reference.update_features(
        features
    )

    assert torch.allclose(
        estimator.hidden,
        reference.hidden
    )

    previous_hidden = estimator.hidden.clone()

    previous_count = estimator.count.clone()

    # Environment 1 receives no new observation

    estimator.update(
        angles,
        velocities,
        valid=torch.tensor([
            False, True, True
        ])
    )

    assert torch.equal(
        estimator.hidden[:, 0],
        previous_hidden[:, 0]
    )

    assert estimator.count.tolist() == [
        1, 2, 2
    ]

    before_reset = estimator.hidden.clone()

    # Reset only environment 1

    estimator.reset(
        torch.tensor([0])
    )

    assert torch.all(
        estimator.hidden[:, 0] == 0
    )

    assert torch.equal(
        estimator.hidden[:, 1:],
        before_reset[:, 1:]
    )

    assert estimator.count.tolist() == [
        0, 2, 2
    ]

    assert torch.allclose(
        estimator.estimate()[0],
        estimator.prior
    )

    print(
        "Online GRU initialization: PASSED"
    )

    print(
        "Frozen model verification: PASSED"
    )

    print(
        "Update interface verification: PASSED"
    )

    print(
        "Masked update verification: PASSED"
    )

    print(
        "Independent reset verification: PASSED"
    )


# ==========================================
# Compare estimators on identical histories
# ==========================================

@torch.no_grad()
def compare(samples):

    records = []

    maximum_streaming_error = 0.0

    eligible_counts = {
        horizon: sum(
            sample["length"] >= horizon
            for sample in samples
        )
        for horizon in HORIZONS
    }

    batches = list(
        batch_iterator(
            samples,
            shuffle=False,
            epoch=0
        )
    )

    for batch_index, batch in enumerate(batches):

        features, targets, _ = collate(batch)

        num_envs = len(batch)

        lengths = torch.tensor([
            sample["length"]
            for sample in batch
        ])

        classical = OnlineDynamicsEstimator(
            num_envs
        )

        gru = OnlineGRUEstimator(
            num_envs
        )

        # Independent full-sequence inference

        full_predictions, _ = gru.model(
            features
        )

        full_predictions = torch.clamp(
            full_predictions,
            min=gru.lower,
            max=gru.upper
        )

        # Streaming inference

        for step in range(features.shape[1]):

            valid = lengths > step

            measurement = features[:, step, :]

            angles = torch.atan2(
                measurement[:, 0],
                measurement[:, 1]
            )

            velocities = measurement[:, 2:]

            classical.update(
                angles,
                velocities,
                valid
            )

            gru.update_features(
                measurement,
                valid
            )

            gru_predictions = gru.estimate()

            # Verify streaming against full inference

            error = (

                gru_predictions[valid]

                - full_predictions[valid, step]

            ).abs().max().item()

            maximum_streaming_error = max(
                maximum_streaming_error,
                error
            )

            assert error < 1e-5

            horizon = step + 1

            if horizon not in HORIZONS:
                continue

            estimates = {

                "prior": gru.prior.expand(
                    num_envs, 3
                ),

                "classical": classical.estimate(),

                "gru": gru_predictions
            }

            for method, prediction in estimates.items():

                assert torch.isfinite(
                    prediction
                ).all()

                for index in valid.nonzero(
                    as_tuple=False
                ).flatten().tolist():

                    actual = targets[index]

                    estimated = prediction[index]

                    errors = (
                        estimated - actual
                    ).abs()

                    records.append({

                        "episode": batch[index]["episode"],

                        "horizon": horizon,

                        "seconds": horizon * 0.1,

                        "method": method,

                        "true_k": actual[0].item(),

                        "true_ux": actual[1].item(),

                        "true_uy": actual[2].item(),

                        "estimated_k": estimated[0].item(),

                        "estimated_ux": estimated[1].item(),

                        "estimated_uy": estimated[2].item(),

                        "error_k": errors[0].item(),

                        "error_ux": errors[1].item(),

                        "error_uy": errors[2].item(),

                        "joint_accurate": int(
                            torch.all(
                                errors <= TOLERANCE
                            ).item()
                        )
                    })

        assert torch.equal(
            gru.count,
            lengths
        )

        assert torch.equal(
            classical.count,
            lengths
        )

        print(
            f"Completed batch "
            f"{batch_index + 1}/{len(batches)}"
        )

    expected_records = (
        sum(eligible_counts.values())
        * len(METHODS)
    )

    assert len(records) == expected_records

    assert len({

        (
            row["episode"],
            row["horizon"],
            row["method"]
        )

        for row in records

    }) == expected_records

    print(
        "\nMaximum streaming equivalence error:",
        maximum_streaming_error
    )

    print(
        "Full-sequence versus streaming: PASSED"
    )

    return (
        records,
        eligible_counts,
        maximum_streaming_error
    )


# ==========================================
# Calculate horizon-specific statistics
# ==========================================

def summarize(records, eligible_counts):

    summary = []

    print("\n" + "=" * 80)

    print(
        "T09d MATCHED ESTIMATOR COMPARISON"
    )

    print("=" * 80)

    for horizon in HORIZONS:

        count = eligible_counts[horizon]

        print(

            f"\nHorizon: {horizon} steps "

            f"({horizon * 0.1:.1f} seconds)"

        )

        print("Eligible episodes:", count)

        if count == 0:

            print("No eligible episodes")

            continue

        for method in METHODS:

            selected = [

                row for row in records

                if row["horizon"] == horizon

                and row["method"] == method
            ]

            assert len(selected) == count

            mae = [

                float(np.mean([

                    row[key]

                    for row in selected

                ]))

                for key in (
                    "error_k",
                    "error_ux",
                    "error_uy"
                )
            ]

            joint_accuracy = (

                np.mean([

                    row["joint_accurate"]

                    for row in selected

                ]) * 100

            )

            summary.append({

                "horizon": horizon,

                "seconds": horizon * 0.1,

                "method": method,

                "eligible_episodes": count,

                "mae_k": mae[0],

                "mae_ux": mae[1],

                "mae_uy": mae[2],

                "joint_accuracy_pct": joint_accuracy
            })

            print(

                f"{method:10s} | "

                f"k: {mae[0]:.4f} | "

                f"ux: {mae[1]:.4f} | "

                f"uy: {mae[2]:.4f} | "

                f"Joint accuracy: {joint_accuracy:.2f}%"
            )

    return summary


# ==========================================
# Save detailed results
# ==========================================

def save_csv(path, records):

    with open(path, "x", newline="") as file:

        writer = csv.DictWriter(

            file,

            fieldnames=records[0].keys()
        )

        writer.writeheader()

        writer.writerows(records)


# ==========================================
# Main experiment
# ==========================================

def main():

    torch.set_num_threads(2)

    torch.manual_seed(42)

    if OUTPUT_DIR.exists():

        raise FileExistsError(OUTPUT_DIR)

    checkpoint = torch.load(

        DEFAULT_CHECKPOINT,

        map_location="cpu",

        weights_only=True
    )

    # Verify that the data match the GRU checkpoint

    expected_hashes = {

        "trajectories": file_hash(
            DATA_DIR / "trajectories.csv"
        ),

        "episodes": file_hash(
            DATA_DIR / "episodes.csv"
        ),

        "geometry_manifest": file_hash(
            MANIFEST_PATH
        )
    }

    assert (
        checkpoint["source_hashes"]
        == expected_hashes
    )

    print(
        "GRU source dataset verification: PASSED"
    )

    datasets = load_dataset()

    samples = datasets["validation"]

    assert len(samples) == 252

    test_online_gru()

    records, counts, streaming_error = compare(
        samples
    )

    summary = summarize(
        records,
        counts
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    save_csv(
        OUTPUT_DIR / "horizon_predictions.csv",
        records
    )

    save_csv(
        OUTPUT_DIR / "horizon_summary.csv",
        summary
    )

    print("\n" + "=" * 65)

    print("T09d ESTIMATOR VALIDATION SUMMARY")

    print("=" * 65)

    print(
        "Validation episodes:",
        len(samples)
    )

    print(
        "Comparison methods:",
        len(METHODS)
    )

    print(
        "Total prediction records:",
        len(records)
    )

    print(
        "Maximum streaming error:",
        streaming_error
    )

    print(
        "Independent GRU reset: PASSED"
    )

    print(
        "Output directory:",
        OUTPUT_DIR
    )

    print(
        "\nT09d ESTIMATOR COMPARISON PASSED"
    )


if __name__ == "__main__":

    main()
