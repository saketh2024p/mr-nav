
import csv
import hashlib
import json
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

from thesis.split_vessel_env import (
    SplitVesselEnv,
    MANIFEST_PATH,
)


# ==========================================
# Configuration
# ==========================================

NUM_ENVS = 512
NUM_ROUNDS = 2
GEOMETRY_SEED = 42
SPLIT_SEED = 2030

CHECKPOINT = Path(
    "thesis/results/T08d_expanded_pilot/"
    "randomized/seed_42/SplitVesselEnv/"
    "20261207_24576_512_0/model_499.pt"
)

OUTPUT_DIR = Path(
    "thesis/results/T09d_gru_data"
)

torch.set_num_threads(2)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# Verify training geometry selection
# ==========================================

config = json.loads(
    (CHECKPOINT.parent / "training_config.json")
    .read_text()
)

training_geometries = json.loads(
    (CHECKPOINT.parent / "training_geometries.json")
    .read_text()
)["geometry_names"]

assert config["mode"] == "randomized"
assert config["dataset_split"] == "train"

assert config["geometry_manifest_hash"] == (
    hashlib.sha256(
        MANIFEST_PATH.read_bytes()
    ).hexdigest()
)

assert len(training_geometries) == NUM_ENVS
assert len(set(training_geometries)) == NUM_ENVS


# ==========================================
# Internal GRU geometry split
# ==========================================

geometry_names = sorted(training_geometries)

rng = random.Random(SPLIT_SEED)
rng.shuffle(geometry_names)

train_geometries = set(geometry_names[:384])

validation_geometries = set(geometry_names[384:])

assert len(train_geometries) == 384
assert len(validation_geometries) == 128

assert not (
    train_geometries & validation_geometries
)

split_map = {
    name: "train"
    if name in train_geometries
    else "validation"

    for name in geometry_names
}


# ==========================================
# Output configuration
# ==========================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

transition_fields = [
    "episode",
    "split",
    "geometry",
    "round",
    "step",
    "dt",
    "alpha",
    "previous_x",
    "previous_y",
    "current_x",
    "current_y",
    "vx",
    "vy",
    "true_k",
    "true_ux",
    "true_uy"
]

episode_fields = [
    "episode",
    "split",
    "geometry",
    "round",
    "action_mode",
    "steps",
    "collected",
    "success",
    "true_k",
    "true_ux",
    "true_uy"
]

statistics = {
    "train": {
        "episodes": 0,
        "transitions": 0,
        "successes": 0
    },
    "validation": {
        "episodes": 0,
        "transitions": 0,
        "successes": 0
    }
}

max_velocity_error = 0.0


# ==========================================
# Trajectory collection
# ==========================================

with (
    open(
        OUTPUT_DIR / "trajectories.csv",
        "x",
        newline=""
    ) as transition_file,

    open(
        OUTPUT_DIR / "episodes.csv",
        "x",
        newline=""
    ) as episode_file
):

    transition_writer = csv.DictWriter(
        transition_file,
        fieldnames=transition_fields
    )

    episode_writer = csv.DictWriter(
        episode_file,
        fieldnames=episode_fields
    )

    transition_writer.writeheader()
    episode_writer.writeheader()

    for round_index in range(NUM_ROUNDS):

        set_seed(2100 + round_index)

        env_cfg = VesselEnvCfg()
        env_cfg.num_envs = NUM_ENVS

        env = SplitVesselEnv(
            env_cfg,
            split="train",
            geometry_seed=GEOMETRY_SEED,
            randomize=False
        )

        assert (
            env.geometry_names
            == training_geometries
        )

        # Independent dynamics assignments

        parameter_rng = np.random.default_rng(
            2200 + round_index
        )

        parameters = np.column_stack((
            parameter_rng.uniform(
                0.5, 1.5, NUM_ENVS
            ),
            parameter_rng.uniform(
                -1.0, 1.0, NUM_ENVS
            ),
            parameter_rng.uniform(
                -1.0, 1.0, NUM_ENVS
            )
        )).astype(np.float32)

        parameter_tensor = torch.tensor(
            parameters,
            device=env.device
        )

        env.actuation_multiplier.copy_(
            parameter_tensor[:, 0]
        )

        env.flow_x.copy_(
            parameter_tensor[:, 1]
        )

        env.flow_y.copy_(
            parameter_tensor[:, 2]
        )

        env.actions.zero_()
        env.compute_observation()

        assert torch.all(
            env.step_counter == 0
        )

        # Load the trained randomized policy

        runner_cfg = RunnerCfg()

        runner_cfg.batch_size = (
            NUM_ENVS * 48
        )

        runner_cfg.log_dir = str(
            OUTPUT_DIR / "_runner"
        )

        runner = OnPolicyRunner(
            env,
            VesselEnvActorCriticCfg(),
            PPOCfg(),
            runner_cfg,
            visualize=False
        )

        runner.load(
            str(CHECKPOINT),
            load_optimizer=False
        )

        policy = runner.alg.actor_critic
        policy.eval()

        normalizer = runner.obs_normalizer
        normalizer.eval()

        normalizer_count = (
            normalizer.count.item()
        )

        action_mode = (
            "stochastic"
            if round_index == 0
            else "deterministic"
        )

        print(
            f"\nCollection round {round_index + 1}"
        )

        print("Action mode:", action_mode)
        print("Geometries:", NUM_ENVS)

        finished = torch.zeros(
            NUM_ENVS,
            dtype=torch.bool,
            device=env.device
        )

        collected = np.zeros(
            NUM_ENVS,
            dtype=np.int64
        )

        obs = env.get_observations()

        # ==================================
        # Collect one episode per geometry
        # ==================================

        with torch.inference_mode():

            for step in range(
                1,
                env.max_episode_length + 2
            ):

                active = ~finished

                previous_pos = env.pos.clone()

                normalized_obs = normalizer(obs)

                if action_mode == "stochastic":

                    actions = policy.act(
                        normalized_obs
                    )

                else:

                    actions = policy.act_inference(
                        normalized_obs
                    )

                assert torch.isfinite(actions).all()

                obs, rewards, dones, extras = (
                    env.step(actions)
                )

                done = dones.bool().reshape(-1)

                valid = active & ~done

                newly_finished = active & done

                velocities = (
                    env.pos - previous_pos
                ) / env.dt

                # Verify displacement-derived velocity

                if valid.any():

                    error = (
                        velocities[valid]
                        - env.vel[valid]
                    ).abs().max().item()

                    max_velocity_error = max(
                        max_velocity_error,
                        error
                    )

                    assert error < 1e-4

                valid_ids = (
                    valid.nonzero(
                        as_tuple=False
                    ).flatten().cpu().tolist()
                )

                old_positions = (
                    previous_pos.cpu().numpy()
                )

                new_positions = (
                    env.pos.cpu().numpy()
                )

                measured_velocities = (
                    velocities.cpu().numpy()
                )

                applied_angles = (
                    env.actions[:, 0]
                    .cpu().numpy()
                )

                # Save nonterminal transitions

                for index in valid_ids:

                    geometry = env.geometry_names[index]
                    split = split_map[geometry]

                    episode_id = (
                        round_index * NUM_ENVS
                        + index + 1
                    )

                    k, ux, uy = parameters[index]

                    vx, vy = (
                        measured_velocities[index]
                    )

                    transition_writer.writerow({
                        "episode": episode_id,
                        "split": split,
                        "geometry": geometry,
                        "round": round_index + 1,
                        "step": step,
                        "dt": env.dt,
                        "alpha": applied_angles[index],
                        "previous_x": old_positions[index, 0],
                        "previous_y": old_positions[index, 1],
                        "current_x": new_positions[index, 0],
                        "current_y": new_positions[index, 1],
                        "vx": vx,
                        "vy": vy,
                        "true_k": k,
                        "true_ux": ux,
                        "true_uy": uy
                    })

                    collected[index] += 1

                    statistics[split]["transitions"] += 1

                # Save completed episode metadata

                finished_ids = (
                    newly_finished.nonzero(
                        as_tuple=False
                    ).flatten().cpu().tolist()
                )

                for index in finished_ids:

                    geometry = env.geometry_names[index]
                    split = split_map[geometry]

                    episode_id = (
                        round_index * NUM_ENVS
                        + index + 1
                    )

                    k, ux, uy = parameters[index]

                    success = int(
                        env.targets_reached[index].item()
                    )

                    assert collected[index] == step - 1

                    episode_writer.writerow({
                        "episode": episode_id,
                        "split": split,
                        "geometry": geometry,
                        "round": round_index + 1,
                        "action_mode": action_mode,
                        "steps": step,
                        "collected": collected[index],
                        "success": success,
                        "true_k": k,
                        "true_ux": ux,
                        "true_uy": uy
                    })

                    statistics[split]["episodes"] += 1
                    statistics[split]["successes"] += success

                finished |= newly_finished

                if step % 100 == 0:

                    print(
                        f"Step {step}: "
                        f"{finished.sum().item()}"
                        f"/{NUM_ENVS} episodes completed"
                    )

                if finished.all().item():
                    break

        assert finished.all().item()

        assert (
            normalizer.count.item()
            == normalizer_count
        )

        print("Round completed successfully")

        del runner, policy, normalizer, env


# ==========================================
# Dataset verification
# ==========================================

assert statistics["train"]["episodes"] == 768
assert statistics["validation"]["episodes"] == 256

assert statistics["train"]["transitions"] > 0
assert statistics["validation"]["transitions"] > 0

total_episodes = sum(
    values["episodes"]
    for values in statistics.values()
)

total_transitions = sum(
    values["transitions"]
    for values in statistics.values()
)

print("\n" + "=" * 65)
print("T09d GRU TRAJECTORY DATASET SUMMARY")
print("=" * 65)

print("Total geometries:", NUM_ENVS)
print("Total episodes:", total_episodes)
print("Total transitions:", total_transitions)

print("Training geometries:", len(train_geometries))
print("Validation geometries:", len(validation_geometries))

print("Geometry overlap:", 0)

print(
    "Maximum velocity measurement error:",
    max_velocity_error
)

for split, values in statistics.items():

    print(f"\nSplit: {split}")

    for key, value in values.items():
        print(f"{key}: {value}")

    print(
        "Success rate:",
        round(
            values["successes"]
            / values["episodes"] * 100,
            2
        )
    )

print("\nOutput directory:", OUTPUT_DIR)

print(
    "\nT09d GRU TRAJECTORY COLLECTION PASSED"
)
