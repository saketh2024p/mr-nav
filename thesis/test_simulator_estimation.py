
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
from thesis.estimate_dynamics import estimate_dynamics


# ==========================================
# Experiment configuration
# ==========================================

SEED = 42
NUM_EPISODES = 20

TRUE_K = 0.75
TRUE_UX = 1.0
TRUE_UY = 0.0

ACTUAL = np.array([
    TRUE_K,
    TRUE_UX,
    TRUE_UY
])

OBSERVATION_COUNTS = [
    5, 10, 20, 50, 100, 200, 500
]

MODEL_PATH = "./saved_model/VesselEnv/model_499.pt"

RESULT_DIR = Path("thesis/results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# Reproducibility
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# Initialize extended environment
# ==========================================

env_cfg = VesselEnvCfg()
env_cfg.num_envs = 1

env = ExtendedVesselEnv(
    env_cfg,
    flow_x=TRUE_UX,
    flow_y=TRUE_UY,
    actuation_strength=TRUE_K
)


# ==========================================
# Load original pretrained PPO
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
estimation_rows = []

max_velocity_difference = 0.0
success_count = 0


print("\nStarting T05 simulator estimation")
print("Device:", env.device)
print("Episodes:", NUM_EPISODES)
print("True parameters:", ACTUAL)
print("Timestep:", env.dt)


# ==========================================
# Collect actual simulator trajectories
# ==========================================

with torch.inference_mode():

    for episode in range(1, NUM_EPISODES + 1):

        episode_actions = []
        episode_velocities = []

        env.actions.zero_()
        env.compute_observation()

        obs = env.get_observations()

        steps = 0

        while True:

            # Record position before movement
            previous_pos = (
                env.pos[0].clone()
            )

            # Generate action using frozen PPO
            normalized_obs = (
                runner.obs_normalizer(obs)
            )

            actions = (
                runner.alg.actor_critic.act(
                    normalized_obs
                )
            )

            # Execute action
            obs, rewards, dones, extras = (
                env.step(actions)
            )

            steps += 1

            # Exclude automatic reset transitions
            if dones[0].item():

                success = bool(
                    env.targets_reached[0].item()
                )

                success_count += int(success)

                break

            # Record position after movement
            current_pos = env.pos[0].clone()

            # Actual processed steering angle
            alpha = env.actions[0, 0].item()

            # Calculate observed velocity
            observed_velocity = (
                (current_pos - previous_pos)
                / env.dt
            )

            # Verify calculated velocity against
            # simulator velocity for debugging only
            velocity_difference = (
                observed_velocity - env.vel[0]
            ).abs().max().item()

            max_velocity_difference = max(
                max_velocity_difference,
                velocity_difference
            )

            velocity = (
                observed_velocity.cpu().numpy()
            )

            episode_actions.append(alpha)
            episode_velocities.append(velocity)

            trajectory_rows.append({
                "episode": episode,
                "step": steps,
                "alpha": alpha,
                "previous_x": previous_pos[0].item(),
                "previous_y": previous_pos[1].item(),
                "current_x": current_pos[0].item(),
                "current_y": current_pos[1].item(),
                "vx": float(velocity[0]),
                "vy": float(velocity[1]),
                "true_k": TRUE_K,
                "true_ux": TRUE_UX,
                "true_uy": TRUE_UY
            })


        # ==================================
        # Estimate dynamics at each horizon
        # ==================================

        episode_actions = np.asarray(
            episode_actions
        )

        episode_velocities = np.asarray(
            episode_velocities
        )

        for n in OBSERVATION_COUNTS:

            row = {
                "episode": episode,
                "observations": n,
                "observation_time": n * env.dt,
                "available_observations": len(
                    episode_actions
                ),
                "status": "too_short",
                "rank": "",
                "condition_number": "",
                "estimated_k": "",
                "estimated_ux": "",
                "estimated_uy": "",
                "error_k": "",
                "error_ux": "",
                "error_uy": ""
            }

            if len(episode_actions) >= n:

                selected_actions = (
                    episode_actions[:n]
                )

                selected_velocities = (
                    episode_velocities[:n]
                )

                # Construct matrix for diagnostics
                A = []

                for alpha in selected_actions:

                    A.append([
                        2 * np.sin(alpha), 1, 0
                    ])

                    A.append([
                        2 * np.cos(alpha), 0, 1
                    ])

                A = np.asarray(A)

                row["rank"] = (
                    np.linalg.matrix_rank(A)
                )

                row["condition_number"] = (
                    np.linalg.cond(A)
                )

                try:

                    estimated = estimate_dynamics(
                        selected_actions,
                        selected_velocities
                    )

                    errors = np.abs(
                        estimated - ACTUAL
                    )

                    row.update({
                        "status": "ok",
                        "estimated_k": estimated[0],
                        "estimated_ux": estimated[1],
                        "estimated_uy": estimated[2],
                        "error_k": errors[0],
                        "error_ux": errors[1],
                        "error_uy": errors[2]
                    })

                except ValueError:

                    row["status"] = "rank_deficient"

            estimation_rows.append(row)

        print(
            f"Episode {episode}/{NUM_EPISODES} | "
            f"Success: {success} | "
            f"Steps: {steps} | "
            f"Collected: {len(episode_actions)}"
        )


# ==========================================
# Save experiment results
# ==========================================

def save_csv(path, rows):

    if not rows:
        return

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    RESULT_DIR / "T05_trajectories.csv",
    trajectory_rows
)

save_csv(
    RESULT_DIR / "T05_estimation_results.csv",
    estimation_rows
)


# ==========================================
# Experimental summary
# ==========================================

print("\n" + "=" * 70)
print("T05 ESTIMATION SUMMARY")
print("=" * 70)

print(f"Episodes: {NUM_EPISODES}")

print(
    f"Success rate: "
    f"{success_count / NUM_EPISODES * 100:.2f}%"
)

print(
    f"Collected transitions: "
    f"{len(trajectory_rows)}"
)

print(
    f"Maximum velocity discrepancy: "
    f"{max_velocity_difference:.8f}"
)

for n in OBSERVATION_COUNTS:

    selected = [
        row for row in estimation_rows
        if row["observations"] == n
    ]

    eligible = [
        row for row in selected
        if row["status"] != "too_short"
    ]

    valid = [
        row for row in selected
        if row["status"] == "ok"
    ]

    print(f"\nObservations: {n}")
    print(f"Observation time: {n * env.dt:.1f}s")

    print(
        f"Eligible episodes: "
        f"{len(eligible)}/{NUM_EPISODES}"
    )

    print(
        f"Valid estimates: "
        f"{len(valid)}/{NUM_EPISODES}"
    )

    if not valid:

        print("No valid estimates.")
        continue

    errors = np.array([
        [
            row["error_k"],
            row["error_ux"],
            row["error_uy"]
        ]
        for row in valid
    ])

    conditions = [
        row["condition_number"]
        for row in valid
    ]

    median = np.median(errors, axis=0)
    p90 = np.percentile(errors, 90, axis=0)

    print(
        f"Median condition number: "
        f"{np.median(conditions):.4f}"
    )

    print(
        f"Median errors: "
        f"k={median[0]:.4f}, "
        f"ux={median[1]:.4f}, "
        f"uy={median[2]:.4f}"
    )

    print(
        f"90th percentile errors: "
        f"k={p90[0]:.4f}, "
        f"ux={p90[1]:.4f}, "
        f"uy={p90[2]:.4f}"
    )

print("\nResults saved to:", RESULT_DIR)
