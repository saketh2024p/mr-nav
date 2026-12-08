
import random
import json
from pathlib import Path

import numpy as np
import torch

from cfg.vessel_env_cfg import (
    VesselEnvCfg,
    VesselEnvActorCriticCfg,
)

from cfg.alg_cfg import PPOCfg, RunnerCfg

from alg.on_policy_runner import OnPolicyRunner

from thesis.domain_randomized_env import (
    DomainRandomizedVesselEnv
)


# ==========================================
# Training configuration
# ==========================================

SEED = 42

NUM_ENVS = 16

STEPS_PER_ENV = 48

NUM_ITERATIONS = 3

BATCH_SIZE = NUM_ENVS * STEPS_PER_ENV

LOG_DIR = Path("thesis/results/T08b_smoke")


# ==========================================
# Reproducibility
# ==========================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

torch.set_num_threads(2)


# ==========================================
# Initialize environment configuration
# ==========================================

env_cfg = VesselEnvCfg()

env_cfg.num_envs = NUM_ENVS


# Preserve original Gaussian noise

env = DomainRandomizedVesselEnv(

    env_cfg,

    randomize=True,

    k_range=(0.5, 1.5),

    flow_x_range=(-1.0, 1.0),

    flow_y_range=(-1.0, 1.0)

)


# ==========================================
# Initialize original PPO configuration
# ==========================================

actor_critic_cfg = VesselEnvActorCriticCfg()

ppo_cfg = PPOCfg()

runner_cfg = RunnerCfg()

runner_cfg.batch_size = BATCH_SIZE

runner_cfg.save_interval = 1

runner_cfg.log_dir = str(LOG_DIR)


# ==========================================
# Initialize PPO training runner
# ==========================================

runner = OnPolicyRunner(

    env,

    actor_critic_cfg,

    ppo_cfg,

    runner_cfg,

    visualize=False

)


# Verify rollout configuration

assert runner.num_steps_per_env == STEPS_PER_ENV

assert env.num_obs == 77

assert BATCH_SIZE % ppo_cfg.num_mini_batches == 0


# ==========================================
# Save training configuration
# ==========================================

run_dir = Path(runner.log_dir)

run_dir.mkdir(
    parents=True,
    exist_ok=True
)

configuration = {

    "seed": SEED,

    "num_envs": NUM_ENVS,

    "steps_per_env": STEPS_PER_ENV,

    "batch_size": BATCH_SIZE,

    "num_iterations": NUM_ITERATIONS,

    "total_transitions": (
        BATCH_SIZE * NUM_ITERATIONS
    ),

    "learning_rate": ppo_cfg.learning_rate,

    "learning_epochs": (
        ppo_cfg.num_learning_epochs
    ),

    "mini_batches": ppo_cfg.num_mini_batches,

    "noise_level": env_cfg.noise_level,

    "k_range": [0.5, 1.5],

    "flow_x_range": [-1.0, 1.0],

    "flow_y_range": [-1.0, 1.0],

    "device": str(env.device),

    "pretrained_weights": False

}

with open(
    run_dir / "training_config.json",
    "w"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# ==========================================
# Record initial actor weights
# ==========================================

initial_actor_weights = {

    name: value.detach().cpu().clone()

    for name, value

    in runner.alg.actor_critic.actor
    .state_dict().items()

}


# ==========================================
# Display training configuration
# ==========================================

print("\nStarting T08b PPO smoke test")

print("Device:", env.device)

print("Number of environments:", NUM_ENVS)

print("Observation features:", env.num_obs)

print("Steps per environment:", STEPS_PER_ENV)

print("Batch size:", BATCH_SIZE)

print("Learning iterations:", NUM_ITERATIONS)

print("Noise level:", env_cfg.noise_level)

print(
    "Total expected transitions:",
    BATCH_SIZE * NUM_ITERATIONS
)

print("\nInitial dynamics parameters:")

print(
    env.get_dynamics_parameters()[:5]
)

print("\nTraining from randomly initialized weights")

print("Training directory:", run_dir)


# ==========================================
# Execute PPO training
# ==========================================

runner.learn(NUM_ITERATIONS)


# ==========================================
# Validate trained model
# ==========================================

final_actor_weights = (
    runner.alg.actor_critic.actor.state_dict()
)

weights_changed = any(

    not torch.equal(

        initial_actor_weights[name],

        value.detach().cpu()

    )

    for name, value

    in final_actor_weights.items()

)

finite_parameters = all(

    torch.isfinite(parameter).all().item()

    for parameter

    in runner.alg.actor_critic.parameters()

)


# ==========================================
# Validate saved checkpoint
# ==========================================

checkpoint_path = (

    run_dir

    / f"model_{runner.current_learning_iteration}.pt"

)

assert checkpoint_path.exists()

checkpoint = torch.load(

    checkpoint_path,

    map_location="cpu",

    weights_only=True

)

checkpoint_matches = all(

    torch.equal(

        value.detach().cpu(),

        checkpoint["model_state_dict"][name]

    )

    for name, value

    in runner.alg.actor_critic.state_dict().items()

)

normalizer_saved = (

    "obs_norm_state_dict" in checkpoint

)


# ==========================================
# Final validation summary
# ==========================================

print("\n" + "=" * 65)

print("T08b PPO SMOKE TEST SUMMARY")

print("=" * 65)

print("Device:", env.device)

print("Learning iterations:", NUM_ITERATIONS)

print(
    "Expected transitions:",
    BATCH_SIZE * NUM_ITERATIONS
)

print(
    "Actual transitions:",
    runner.tot_timesteps
)

print("Actor weights changed:", weights_changed)

print("Finite model parameters:", finite_parameters)

print("Checkpoint saved:", checkpoint_path.exists())

print("Checkpoint matches model:", checkpoint_matches)

print("Observation normalizer saved:", normalizer_saved)

print("Checkpoint path:", checkpoint_path)

assert runner.tot_timesteps == (
    BATCH_SIZE * NUM_ITERATIONS
)

assert weights_changed

assert finite_parameters

assert checkpoint_matches

assert normalizer_saved

if runner.writer is not None:

    runner.writer.close()

print("\nT08b PPO SMOKE TEST PASSED")