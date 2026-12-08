
import csv
from pathlib import Path

import torch

from torch.utils.data import DataLoader

from thesis.gru_estimator import (
    TrajectoryDataset,
    GRUDynamicsEstimator,
    collate_trajectories,
    DATA_PATH,
    OBSERVATION_COUNTS
)


# ==========================================
# Training configuration
# ==========================================

SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 10

DEVICE = torch.device("cpu")

RESULT_DIR = Path("thesis/results")

MODEL_PATH = RESULT_DIR / "T07c_gru.pt"

HISTORY_PATH = (
    RESULT_DIR / "T07c_training_history.csv"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

if MODEL_PATH.exists() or HISTORY_PATH.exists():

    raise FileExistsError(
        "Training results already exist. "
        "Preserve them before rerunning."
    )


# ==========================================
# Reproducibility
# ==========================================

torch.manual_seed(SEED)

torch.set_num_threads(2)


# ==========================================
# Load training and validation datasets
# ==========================================

train_dataset = TrajectoryDataset(

    DATA_PATH,

    split="train",

    observation_counts=OBSERVATION_COUNTS

)

validation_dataset = TrajectoryDataset(

    DATA_PATH,

    split="validation",

    observation_counts=OBSERVATION_COUNTS

)


# Verify dataset separation

train_episodes = {

    sample["episode"]

    for sample in train_dataset.samples

}

validation_episodes = {

    sample["episode"]

    for sample in validation_dataset.samples

}

assert not (
    train_episodes & validation_episodes
), "Data leakage between train and validation"


assert len(train_dataset) > 0
assert len(validation_dataset) > 0


train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    collate_fn=collate_trajectories

)

validation_loader = DataLoader(

    validation_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    collate_fn=collate_trajectories

)


# ==========================================
# Initialize model and optimizer
# ==========================================

model = GRUDynamicsEstimator().to(DEVICE)

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE

)


# Half-widths of intended parameter ranges

error_scales = torch.tensor(

    [0.5, 1.0, 1.0],

    dtype=torch.float32,

    device=DEVICE

)


# ==========================================
# Loss function
# ==========================================

def calculate_loss(predictions, targets):

    normalized_errors = (

        (predictions - targets)
        / error_scales

    )

    return (
        normalized_errors.square().mean()
    )


# ==========================================
# Execute one epoch
# ==========================================

def run_epoch(loader, training):

    model.train(training)

    total_loss = 0.0

    total_absolute_error = torch.zeros(
        3, device=DEVICE
    )

    total_samples = 0


    for features, lengths, targets in loader:

        features = features.to(DEVICE)

        targets = targets.to(DEVICE)


        if training:

            optimizer.zero_grad()


        with torch.set_grad_enabled(training):

            predictions = model(
                features,
                lengths
            )

            loss = calculate_loss(

                predictions,
                targets

            )


            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(

                    model.parameters(),

                    max_norm=1.0

                )

                optimizer.step()


        batch_size = targets.shape[0]

        total_loss += (
            loss.item() * batch_size
        )


        absolute_errors = (

            predictions.detach() - targets

        ).abs()


        total_absolute_error += (
            absolute_errors.sum(dim=0)
        )

        total_samples += batch_size


    average_loss = (
        total_loss / total_samples
    )

    average_absolute_error = (

        total_absolute_error
        / total_samples

    ).cpu().numpy()


    return (
        average_loss,
        average_absolute_error
    )


# ==========================================
# Training loop
# ==========================================

best_validation_loss = float("inf")

best_epoch = 0

best_state = None

epochs_without_improvement = 0

history = []


print("\nStarting T07c GRU training")

print("Device:", DEVICE)

print("Training samples:", len(train_dataset))

print(
    "Validation samples:",
    len(validation_dataset)
)

print("Maximum epochs:", MAX_EPOCHS)

print()


for epoch in range(1, MAX_EPOCHS + 1):


    # Train neural network

    train_loss, train_mae = run_epoch(

        train_loader,

        training=True

    )


    # Evaluate on validation dataset

    validation_loss, validation_mae = run_epoch(

        validation_loader,

        training=False

    )


    history.append({

        "epoch": epoch,

        "train_loss": train_loss,

        "validation_loss": validation_loss,

        "train_mae_k": float(train_mae[0]),

        "train_mae_ux": float(train_mae[1]),

        "train_mae_uy": float(train_mae[2]),

        "validation_mae_k": float(
            validation_mae[0]
        ),

        "validation_mae_ux": float(
            validation_mae[1]
        ),

        "validation_mae_uy": float(
            validation_mae[2]
        )

    })


    print(

        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "

        f"Train loss: {train_loss:.6f} | "

        f"Validation loss: {validation_loss:.6f} | "

        f"MAE: k={validation_mae[0]:.4f}, "

        f"ux={validation_mae[1]:.4f}, "

        f"uy={validation_mae[2]:.4f}",

        flush=True

    )


    # Retain best validation model

    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        best_epoch = epoch

        best_state = {

            name: value.detach().cpu().clone()

            for name, value
            in model.state_dict().items()

        }

        epochs_without_improvement = 0


    else:

        epochs_without_improvement += 1


    # Early stopping

    if epochs_without_improvement >= PATIENCE:

        print(

            f"\nEarly stopping at epoch {epoch}"

        )

        break


# ==========================================
# Restore best model
# ==========================================

if best_state is None:

    raise RuntimeError(
        "No valid model checkpoint obtained."
    )

model.load_state_dict(best_state)


# Evaluate selected checkpoint

best_loss, best_mae = run_epoch(

    validation_loader,

    training=False

)


# ==========================================
# Save trained model
# ==========================================

torch.save({

    "model_state_dict": best_state,

    "input_size": 4,

    "hidden_size": 32,

    "output_size": 3,

    "best_epoch": best_epoch,

    "validation_loss": best_validation_loss,

    "observation_counts": OBSERVATION_COUNTS,

    "seed": SEED,

    "learning_rate": LEARNING_RATE,

    "batch_size": BATCH_SIZE,

    "error_scales": [0.5, 1.0, 1.0]

}, MODEL_PATH)


# ==========================================
# Save training history
# ==========================================

with open(
    HISTORY_PATH, "x", newline=""
) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=history[0].keys()

    )

    writer.writeheader()

    writer.writerows(history)


# ==========================================
# Final training summary
# ==========================================

print("\n" + "=" * 65)

print("T07c GRU TRAINING SUMMARY")

print("=" * 65)

print("Epochs completed:", len(history))

print("Best epoch:", best_epoch)

print(
    f"Best validation loss: {best_loss:.6f}"
)

print("\nBest model validation errors")

print(f"Actuation MAE: {best_mae[0]:.6f}")

print(f"Flow X MAE:    {best_mae[1]:.6f}")

print(f"Flow Y MAE:    {best_mae[2]:.6f}")

print("\nModel saved to:", MODEL_PATH)

print("History saved to:", HISTORY_PATH)
