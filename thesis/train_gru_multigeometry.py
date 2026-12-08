
import csv
import hashlib
import random

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch.nn.utils.rnn import pad_sequence


# ==========================================
# Configuration
# ==========================================

SEED = 42

BATCH_SIZE = 32

MAX_EPOCHS = 50

PATIENCE = 10

LEARNING_RATE = 0.001

HIDDEN_SIZE = 32

HORIZONS = [
    1, 2, 5, 10, 20, 50,
    100, 200, 500, 1000, 1500
]

DATA_DIR = Path(
    "thesis/results/T09d_gru_data"
)

OUTPUT_DIR = Path(
    "thesis/results/T09d_gru_training"
)

MANIFEST_PATH = Path(
    "thesis/geometry_split_manifest.csv"
)

PRIOR = torch.tensor([1.0, 0.0, 0.0])

LOWER = torch.tensor([0.5, -1.0, -1.0])

UPPER = torch.tensor([1.5, 1.0, 1.0])

SCALE = torch.tensor([0.5, 1.0, 1.0])


# ==========================================
# Recurrent dynamics estimator
# ==========================================

class MultiGeometryGRU(nn.Module):

    def __init__(self, hidden_size=32):

        super().__init__()

        self.gru = nn.GRU(
            input_size=4,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.head = nn.Linear(
            hidden_size,
            3
        )

    def forward(self, features, hidden=None):

        output, hidden = self.gru(
            features,
            hidden
        )

        predictions = self.head(output)

        return predictions, hidden


# ==========================================
# Dataset fingerprint
# ==========================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ==========================================
# Read ground-truth parameters
# ==========================================

def read_parameters(row):

    return np.array([

        float(row["true_k"]),

        float(row["true_ux"]),

        float(row["true_uy"])

    ], dtype=np.float32)


# ==========================================
# Load and validate trajectory dataset
# ==========================================

def load_dataset():

    with open(
        MANIFEST_PATH,
        newline=""
    ) as file:

        allowed_geometries = {

            row["filename"]

            for row in csv.DictReader(file)

            if row["split"] == "train"

        }

    metadata = {}

    with open(
        DATA_DIR / "episodes.csv",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            episode = int(row["episode"])

            assert episode not in metadata

            assert row["split"] in (
                "train",
                "validation"
            )

            assert (
                row["geometry"]
                in allowed_geometries
            )

            target = read_parameters(row)

            assert np.isfinite(target).all()

            assert np.all(
                target >= LOWER.numpy()
            )

            assert np.all(
                target <= UPPER.numpy()
            )

            metadata[episode] = row

    assert len(metadata) == 1024

    split_counts = Counter(

        row["split"]

        for row in metadata.values()

    )

    assert split_counts == {
        "train": 768,
        "validation": 256
    }

    train_geometries = {

        row["geometry"]

        for row in metadata.values()

        if row["split"] == "train"

    }

    validation_geometries = {

        row["geometry"]

        for row in metadata.values()

        if row["split"] == "validation"

    }

    assert len(train_geometries) == 384

    assert len(validation_geometries) == 128

    assert not (
        train_geometries
        & validation_geometries
    )

    geometry_counts = Counter(

        row["geometry"]

        for row in metadata.values()

    )

    assert all(

        count == 2

        for count in geometry_counts.values()

    )

    geometry_rounds = defaultdict(set)

    for row in metadata.values():

        geometry_rounds[row["geometry"]].add(
            int(row["round"])
        )

    assert all(

        rounds == {1, 2}

        for rounds in geometry_rounds.values()

    )

    # Group measurements by episode

    histories = defaultdict(list)

    total_transitions = 0

    with open(
        DATA_DIR / "trajectories.csv",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            episode = int(row["episode"])

            assert episode in metadata

            info = metadata[episode]

            assert row["geometry"] == info["geometry"]

            assert row["split"] == info["split"]

            assert row["round"] == info["round"]

            assert np.allclose(

                read_parameters(row),

                read_parameters(info),

                atol=1e-6,

                rtol=0

            )

            alpha = float(row["alpha"])

            vx = float(row["vx"])

            vy = float(row["vy"])

            assert np.isfinite(
                [alpha, vx, vy]
            ).all()

            histories[episode].append((

                int(row["step"]),

                np.sin(alpha),

                np.cos(alpha),

                vx,

                vy

            ))

            total_transitions += 1

    assert total_transitions == 379821

    # ======================================
    # Create episode-level training samples
    # ======================================

    datasets = {
        "train": [],
        "validation": []
    }

    horizon_counts = {
        "train": Counter(),
        "validation": Counter()
    }

    skipped = Counter()

    for episode, info in metadata.items():

        history = sorted(
            histories[episode],
            key=lambda row: row[0]
        )

        length = len(history)

        assert length == int(
            info["collected"]
        )

        assert length == (
            int(info["steps"]) - 1
        )

        if length == 0:

            skipped[info["split"]] += 1

            continue

        assert [

            row[0]

            for row in history

        ] == list(range(1, length + 1))

        features = torch.tensor(

            np.array([

                row[1:]

                for row in history

            ], dtype=np.float32)

        )

        target = torch.from_numpy(
            read_parameters(info)
        )

        selected_horizons = sorted(set(

            [

                n

                for n in HORIZONS

                if n <= length

            ]

            + [length]

        ))

        split = info["split"]

        for n in HORIZONS:

            if n <= length:

                horizon_counts[split][n] += 1

        datasets[split].append({

            "episode": episode,

            "features": features,

            "target": target,

            "length": length,

            "horizons": selected_horizons

        })

    print("\nDataset verification PASSED")

    print("Total transitions:", total_transitions)

    print("Training geometries:", len(train_geometries))

    print("Validation geometries:", len(validation_geometries))

    for split, samples in datasets.items():

        print(f"\nSplit: {split}")

        print("Eligible episodes:", len(samples))

        print("Skipped empty episodes:", skipped[split])

        print("Available episodes at each horizon:")

        for n in HORIZONS:

            print(
                f"  {n:4d} steps: "
                f"{horizon_counts[split][n]}"
            )

    assert datasets["train"]

    assert datasets["validation"]

    return datasets


# ==========================================
# Length-aware mini-batches
# ==========================================

def batch_iterator(samples, shuffle, epoch):

    ordered = sorted(

        samples,

        key=lambda sample: sample["length"]

    )

    batches = [

        ordered[i:i + BATCH_SIZE]

        for i in range(
            0,
            len(ordered),
            BATCH_SIZE
        )

    ]

    if shuffle:

        rng = random.Random(
            SEED + epoch
        )

        rng.shuffle(batches)

    yield from batches


# ==========================================
# Pad sequences and select valid horizons
# ==========================================

def collate(samples):

    features = pad_sequence(

        [

            sample["features"]

            for sample in samples

        ],

        batch_first=True

    )

    targets = torch.stack([

        sample["target"]

        for sample in samples

    ])

    mask = torch.zeros(

        features.shape[:2],

        dtype=torch.bool

    )

    for index, sample in enumerate(samples):

        for horizon in sample["horizons"]:

            mask[index, horizon - 1] = True

    return features, targets, mask


# ==========================================
# Training or validation epoch
# ==========================================

def run_epoch(
    model,
    samples,
    optimizer=None,
    epoch=0
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0

    total_mae = torch.zeros(3)

    total_prior_mae = torch.zeros(3)

    total_episodes = 0

    with torch.set_grad_enabled(training):

        for batch in batch_iterator(

            samples,

            shuffle=training,

            epoch=epoch

        ):

            features, targets, mask = collate(
                batch
            )

            predictions, _ = model(
                features
            )

            assert torch.isfinite(
                predictions
            ).all()

            # Normalize parameter errors
            # using parameter half-ranges

            errors = (

                predictions
                - targets[:, None, :]

            ) / SCALE

            squared_errors = (

                errors.square().mean(dim=-1)

            )

            weights = mask.float()

            valid_counts = weights.sum(
                dim=1
            )

            # Give every episode equal weight

            episode_losses = (

                (squared_errors * weights)
                .sum(dim=1)

                / valid_counts

            )

            loss = episode_losses.mean()

            assert torch.isfinite(loss)

            if training:

                optimizer.zero_grad()

                loss.backward()

                nn.utils.clip_grad_norm_(

                    model.parameters(),

                    max_norm=1.0,

                    error_if_nonfinite=True

                )

                optimizer.step()

            # Bounded predictions for diagnostics

            bounded = torch.clamp(

                predictions.detach(),

                min=LOWER,

                max=UPPER

            )

            absolute_errors = (

                bounded
                - targets[:, None, :]

            ).abs()

            episode_mae = (

                (

                    absolute_errors

                    * weights.unsqueeze(-1)

                ).sum(dim=1)

                / valid_counts.unsqueeze(-1)

            )

            total_mae += (
                episode_mae.sum(dim=0)
            )

            total_prior_mae += (

                (targets - PRIOR)
                .abs().sum(dim=0)

            )

            size = len(batch)

            total_loss += (
                loss.item() * size
            )

            total_episodes += size

    return {

        "loss": (
            total_loss / total_episodes
        ),

        "mae": (

            total_mae / total_episodes

        ).tolist(),

        "prior_mae": (

            total_prior_mae / total_episodes

        ).tolist()

    }


# ==========================================
# Main supervised training
# ==========================================

def main():

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    torch.set_num_threads(2)

    datasets = load_dataset()

    model = MultiGeometryGRU(
        hidden_size=HIDDEN_SIZE
    )

    num_parameters = sum(

        parameter.numel()

        for parameter in model.parameters()

    )

    assert num_parameters == 3747

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE

    )

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=False

    )

    checkpoint_path = (

        OUTPUT_DIR / "best_gru.pt"

    )

    source_hashes = {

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

    print("\nStarting T09d GRU training")

    print("Device: cpu")

    print("Trainable parameters:", num_parameters)

    print("Training episodes:", len(datasets["train"]))

    print("Validation episodes:", len(datasets["validation"]))

    best_loss = float("inf")

    best_epoch = 0

    stale_epochs = 0

    history_fields = [

        "epoch",

        "train_loss",

        "validation_loss",

        "validation_mae_k",

        "validation_mae_ux",

        "validation_mae_uy"

    ]

    with open(

        OUTPUT_DIR / "training_history.csv",

        "x",

        newline=""

    ) as history_file:

        writer = csv.DictWriter(

            history_file,

            fieldnames=history_fields

        )

        writer.writeheader()

        for epoch in range(
            1,
            MAX_EPOCHS + 1
        ):

            train_metrics = run_epoch(

                model,

                datasets["train"],

                optimizer=optimizer,

                epoch=epoch

            )

            val_metrics = run_epoch(

                model,

                datasets["validation"]

            )

            val_loss = val_metrics["loss"]

            mae_k, mae_ux, mae_uy = (
                val_metrics["mae"]
            )

            writer.writerow({

                "epoch": epoch,

                "train_loss": train_metrics["loss"],

                "validation_loss": val_loss,

                "validation_mae_k": mae_k,

                "validation_mae_ux": mae_ux,

                "validation_mae_uy": mae_uy

            })

            history_file.flush()

            print(

                f"Epoch {epoch:02d} | "

                f"Train: {train_metrics['loss']:.6f} | "

                f"Val: {val_loss:.6f} | "

                f"MAE k: {mae_k:.4f} | "

                f"ux: {mae_ux:.4f} | "

                f"uy: {mae_uy:.4f}",

                flush=True

            )

            if val_loss < best_loss:

                best_loss = val_loss

                best_epoch = epoch

                stale_epochs = 0

                torch.save({

                    "model_state_dict": (
                        model.state_dict()
                    ),

                    "input_size": 4,

                    "hidden_size": HIDDEN_SIZE,

                    "output_size": 3,

                    "num_layers": 1,

                    "seed": SEED,

                    "epoch": epoch,

                    "validation_loss": val_loss,

                    "validation_mae": (
                        val_metrics["mae"]
                    ),

                    "horizons": HORIZONS,

                    "source_hashes": source_hashes

                }, checkpoint_path)

            else:

                stale_epochs += 1

            if stale_epochs >= PATIENCE:

                print(

                    "\nEarly stopping at epoch:",

                    epoch

                )

                break

    # ======================================
    # Restore and verify best checkpoint
    # ======================================

    checkpoint = torch.load(

        checkpoint_path,

        map_location="cpu",

        weights_only=True

    )

    model.load_state_dict(

        checkpoint["model_state_dict"]

    )

    final_metrics = run_epoch(

        model,

        datasets["validation"]

    )

    assert np.isclose(

        final_metrics["loss"],

        best_loss,

        atol=1e-6

    )

    assert all(

        torch.isfinite(parameter).all().item()

        for parameter in model.parameters()

    )

    print("\n" + "=" * 65)

    print("T09d MULTI-GEOMETRY GRU TRAINING SUMMARY")

    print("=" * 65)

    print("Training episodes:", len(datasets["train"]))

    print("Validation episodes:", len(datasets["validation"]))

    print("Trainable parameters:", num_parameters)

    print("Best epoch:", best_epoch)

    print("Best validation loss:", best_loss)

    print("\nGRU validation MAE:")

    for name, value in zip(

        ["k", "ux", "uy"],

        final_metrics["mae"]

    ):

        print(f"{name}: {value:.6f}")

    print("\nConstant-prior validation MAE:")

    for name, value in zip(

        ["k", "ux", "uy"],

        final_metrics["prior_mae"]

    ):

        print(f"{name}: {value:.6f}")

    print("\nCheckpoint:", checkpoint_path)

    print("\nT09d GRU TRAINING PASSED")


if __name__ == "__main__":

    main()
