
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from torch.nn.utils.rnn import (
    pad_sequence,
    pack_padded_sequence,
)


# ==========================================
# Configuration
# ==========================================

DATA_PATH = Path(
    "thesis/results/T07a_trajectories.csv"
)

OBSERVATION_COUNTS = [
    5, 10, 20, 50, 100, 200, 500
]

INPUT_SIZE = 4
HIDDEN_SIZE = 32
OUTPUT_SIZE = 3


# ==========================================
# Trajectory dataset
# ==========================================

class TrajectoryDataset(Dataset):

    def __init__(
        self,
        csv_path,
        split,
        observation_counts
    ):

        episodes = defaultdict(list)

        self.samples = []

        with open(csv_path, newline="") as file:

            reader = csv.DictReader(file)

            for row in reader:

                if row["split"] == split:

                    episode = int(row["episode"])

                    episodes[episode].append(row)


        # Process complete episodes

        for episode, rows in sorted(
            episodes.items()
        ):

            rows.sort(
                key=lambda row: int(row["step"])
            )

            steps = [
                int(row["step"])
                for row in rows
            ]

            # Check for missing or duplicate steps

            expected_steps = list(
                range(1, len(rows) + 1)
            )

            if steps != expected_steps:

                raise ValueError(
                    f"Invalid steps in episode {episode}"
                )


            # Extract observed steering angles

            actions = np.array([
                float(row["alpha"])
                for row in rows
            ])


            # Extract observed velocities

            velocities = np.array([

                [
                    float(row["vx"]),
                    float(row["vy"])
                ]

                for row in rows
            ])


            # Four input features per timestep

            features = np.column_stack((

                np.sin(actions),
                np.cos(actions),
                velocities[:, 0],
                velocities[:, 1]

            ))


            # Ground-truth labels

            all_targets = np.array([

                [
                    float(row["true_k"]),
                    float(row["true_ux"]),
                    float(row["true_uy"])
                ]

                for row in rows
            ])

            if not np.allclose(
                all_targets,
                all_targets[0]
            ):

                raise ValueError(
                    f"Dynamics changed in episode {episode}"
                )

            if not np.isfinite(features).all():

                raise ValueError(
                    f"Invalid features in episode {episode}"
                )

            if not np.isfinite(all_targets).all():

                raise ValueError(
                    f"Invalid labels in episode {episode}"
                )

            target = all_targets[0]


            # Convert into PyTorch tensors

            features = torch.tensor(
                features,
                dtype=torch.float32
            )

            target = torch.tensor(
                target,
                dtype=torch.float32
            )


            # Create different observation horizons

            for n in observation_counts:

                if len(features) >= n:

                    self.samples.append({

                        "episode": episode,
                        "length": n,

                        "features": features[:n],

                        "target": target

                    })


    def __len__(self):

        return len(self.samples)


    def __getitem__(self, index):

        return self.samples[index]


# ==========================================
# Handle variable-length sequences
# ==========================================

def collate_trajectories(batch):

    features = [

        sample["features"]
        for sample in batch

    ]

    targets = torch.stack([

        sample["target"]
        for sample in batch

    ])

    lengths = torch.tensor([

        sample["length"]
        for sample in batch

    ], dtype=torch.long)


    padded_features = pad_sequence(
        features,
        batch_first=True
    )


    return (
        padded_features,
        lengths,
        targets
    )


# ==========================================
# GRU dynamics estimator
# ==========================================

class GRUDynamicsEstimator(nn.Module):

    def __init__(self):

        super().__init__()

        self.gru = nn.GRU(

            input_size=INPUT_SIZE,

            hidden_size=HIDDEN_SIZE,

            num_layers=1,

            batch_first=True

        )

        self.output_layer = nn.Linear(

            HIDDEN_SIZE,
            OUTPUT_SIZE

        )


    def forward(self, features, lengths):

        # Prevent padding from influencing
        # the final hidden state

        packed_features = pack_padded_sequence(

            features,

            lengths.cpu(),

            batch_first=True,

            enforce_sorted=False

        )


        # Process sequential observations

        _, hidden = self.gru(
            packed_features
        )


        # Obtain final hidden representation

        final_hidden = hidden[-1]


        # Predict k, ux and uy

        predictions = self.output_layer(
            final_hidden
        )


        return predictions


# ==========================================
# Architecture validation
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    dataset = TrajectoryDataset(

        DATA_PATH,

        split="train",

        observation_counts=OBSERVATION_COUNTS

    )

    print("\nT07b GRU architecture validation")

    print("Training samples:", len(dataset))


    print("\nSamples by observation count")

    for n in OBSERVATION_COUNTS:

        count = sum(

            sample["length"] == n

            for sample in dataset.samples

        )

        print(f"{n} observations: {count}")


    loader = DataLoader(

        dataset,

        batch_size=8,

        shuffle=True,

        collate_fn=collate_trajectories

    )


    features, lengths, targets = next(
        iter(loader)
    )


    model = GRUDynamicsEstimator()

    model.eval()

    with torch.no_grad():

        predictions = model(
            features,
            lengths
        )


    parameter_count = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )


    print("\nModel architecture:")

    print(model)


    print(
        "\nTrainable parameters:",
        parameter_count
    )

    print(
        "Input shape:",
        features.shape
    )

    print(
        "Sequence lengths:",
        lengths.tolist()
    )

    print(
        "Target shape:",
        targets.shape
    )

    print(
        "Prediction shape:",
        predictions.shape
    )


    print("\nExample actual parameters:")

    print(targets[0])


    print("\nExample predicted parameters:")

    print(predictions[0])


    assert predictions.shape == targets.shape

    assert torch.isfinite(predictions).all()

    assert parameter_count == 3747


    print("\nGRU architecture validation PASSED")