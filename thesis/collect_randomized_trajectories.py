
import csv
import random
from pathlib import Path

import numpy as np
import torch

from cfg.vessel_env_cfg import (
    VesselEnvCfg,
    VesselEnvActorCriticCfg,
)

from cfg.alg_cfg import PPOCfg, RunnerCfg
from alg.on_policy_runner import OnPolicyRunner

from experiments.extended_vessel_env import ExtendedVesselEnv


# ==========================================
# Configuration
# ==========================================

SEED = 42
PARAMETER_SEED = 2027

NUM_EPISODES = 150
TRAIN_EPISODES = 100
VALIDATION_EPISODES = 25

MODEL_PATH = "./saved_model/VesselEnv/model_499.pt"

RESULT_DIR = Path("thesis/results")

TRAJECTORY_PATH = (
    RESULT_DIR / "T07a_trajectories.csv"
)

EPISODE_PATH = (
    RESULT_DIR / "T07a_episodes.csv"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Protect previously collected results
if TRAJECTORY_PATH.exists() or EPISODE_PATH.exists():

    raise FileExistsError(
        "T07a results already exist. "
        "Preserve them before rerunning."
    )


# ==========================================
# Reproducibility
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

parameter_rng = np.random.default_rng(
    PARAMETER_SEED
)


# ==========================================
# Initialize environment
# ==========================================

env_cfg = VesselEnvCfg()
env_cfg.num_envs = 1

env = ExtendedVesselEnv(
    env_cfg,
    flow_x=0.0,
    flow_y=0.0,
    actuation_strength=1.0
)


# ==========================================
# Load frozen PPO
# ==========================================

runner = OnPolicyRunner(
    env,
    VesselEnvActorCriticCfg(),
    PPOCfg(),
    RunnerCfg(),
    visualize=False
)

runner.load(
    MODEL_PATH,
    load_optimizer=False
)

runner.alg.actor_critic.eval()
runner.obs_normalizer.eval()


# ==========================================
# Result storage
# ==========================================

trajectory_rows = []
episode_rows = []

max_velocity_difference = 0.0


print("\nStarting randomized trajectory collection")
print("Device:", env.device)
print("Episodes:", NUM_EPISODES)


# ==========================================
# Collect randomized episodes
# ==========================================

with torch.inference_mode():

    for episode in range(1, NUM_EPISODES + 1):

        # Assign dataset split by episode

        if episode <= TRAIN_EPISODES:

            split = "train"

        elif episode <= (
            TRAIN_EPISODES + VALIDATION_EPISODES
        ):

            split = "validation"

        else:

            split = "test"


        # Randomize unknown dynamics

        true_k = float(
            parameter_rng.uniform(0.5, 1.5)
        )

        true_ux = float(
            parameter_rng.uniform(-1.0, 1.0)
        )

        true_uy = float(
            parameter_rng.uniform(-1.0, 1.0)
        )


        # Apply randomized parameters

        env.flow_x = true_ux
        env.flow_y = true_uy

        env.actuation_multiplier.fill_(
            true_k
        )

        # Read actual applied float32 multiplier

        true_k = (
            env.actuation_multiplier[0].item()
        )


        # Compute initial observation

        env.actions.zero_()
        env.compute_observation()

        obs = env.get_observations()

        steps = 0
        collected = 0


        # ==================================
        # Navigate using original PPO
        # ==================================

        while True:

            previous_pos = env.pos[0].clone()

            normalized_obs = (
                runner.obs_normalizer(obs)
            )

            actions = (
                runner.alg.actor_critic.act(
                    normalized_obs
                )
            )

            obs, rewards, dones, extras = (
                env.step(actions)
            )

            steps += 1


            # Exclude automatic reset transition

            if dones[0].item():

                success = bool(
                    env.targets_reached[0].item()
                )

                break


            # Collect observable movement

            current_pos = env.pos[0].clone()

            alpha = env.actions[0, 0].item()

            velocity = (
                (current_pos - previous_pos)
                / env.dt
            )


            # Verify velocity calculation

            discrepancy = (
                velocity - env.vel[0]
            ).abs().max().item()

            max_velocity_difference = max(
                max_velocity_difference,
                discrepancy
            )


            # Save training observation

            trajectory_rows.append({

                "episode": episode,
                "split": split,
                "step": steps,
                "dt": env.dt,

                "alpha": alpha,

                "previous_x": previous_pos[0].item(),
                "previous_y": previous_pos[1].item(),

                "current_x": current_pos[0].item(),
                "current_y": current_pos[1].item(),

                "vx": velocity[0].item(),
                "vy": velocity[1].item(),

                "true_k": true_k,
                "true_ux": true_ux,
                "true_uy": true_uy

            })

            collected += 1


        # Record episode-level information

        episode_rows.append({

            "episode": episode,
            "split": split,

            "true_k": true_k,
            "true_ux": true_ux,
            "true_uy": true_uy,

            "success": int(success),
            "steps": steps,
            "collected": collected

        })


        print(

            f"Episode {episode}/{NUM_EPISODES} | "
            f"Split: {split} | "
            f"k={true_k:.3f} | "
            f"ux={true_ux:.3f} | "
            f"uy={true_uy:.3f} | "
            f"Success: {success} | "
            f"Collected: {collected}"

        )


# ==========================================
# Save dataset
# ==========================================

def save_csv(path, rows):

    if not rows:

        raise RuntimeError(
            f"No observations collected for {path}"
        )

    with open(path, "x", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    TRAJECTORY_PATH,
    trajectory_rows
)

save_csv(
    EPISODE_PATH,
    episode_rows
)


# ==========================================
# Dataset summary
# ==========================================

print("\n" + "=" * 65)
print("T07a DATASET COLLECTION SUMMARY")
print("=" * 65)

print("Total episodes:", len(episode_rows))

print(
    "Total transitions:",
    len(trajectory_rows)
)

print(
    f"Maximum velocity discrepancy: "
    f"{max_velocity_difference:.8f}"
)


for split in ["train", "validation", "test"]:

    selected = [

        row for row in episode_rows
        if row["split"] == split

    ]

    transitions = sum(
        row["collected"] for row in selected
    )

    success_rate = (

        sum(row["success"] for row in selected)
        / len(selected) * 100

    )

    print(f"\nSplit: {split}")
    print("Episodes:", len(selected))
    print("Transitions:", transitions)

    print(
        f"Frozen PPO success rate: "
        f"{success_rate:.2f}%"
    )


print("\nParameter ranges")

for parameter in [
    "true_k",
    "true_ux",
    "true_uy"
]:

    values = [

        row[parameter]
        for row in episode_rows

    ]

    print(

        f"{parameter}: "
        f"min={min(values):.4f}, "
        f"max={max(values):.4f}"

    )


print("\nDataset saved to:", TRAJECTORY_PATH)
print("Episode metadata saved to:", EPISODE_PATH)
