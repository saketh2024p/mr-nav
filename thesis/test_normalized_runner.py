
import random

import numpy as np
import torch

from pathlib import Path

from cfg.vessel_env_cfg import (
    VesselEnvCfg,
    VesselEnvActorCriticCfg,
)

from cfg.alg_cfg import PPOCfg, RunnerCfg

from thesis.split_vessel_env import SplitVesselEnv

from thesis.normalized_runner import (
    NormalizedOnPolicyRunner
)


# ==========================================
# Configuration
# ==========================================

SEED = 42

NUM_ENVS = 16

STEPS_PER_ENV = 48

NUM_ITERATIONS = 3

BATCH_SIZE = NUM_ENVS * STEPS_PER_ENV


random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

torch.set_num_threads(2)


# ==========================================
# Initialize training environment
# ==========================================

env_cfg = VesselEnvCfg()

env_cfg.num_envs = NUM_ENVS


env = SplitVesselEnv(

    env_cfg,

    split="train",

    geometry_seed=42,

    randomize=True

)


# ==========================================
# Initialize corrected PPO runner
# ==========================================

runner_cfg = RunnerCfg()

runner_cfg.batch_size = BATCH_SIZE

runner_cfg.save_interval = 1

runner_cfg.log_dir = (
    "thesis/results/T08c_normalization"
)


runner = NormalizedOnPolicyRunner(

    env,

    VesselEnvActorCriticCfg(),

    PPOCfg(),

    runner_cfg,

    visualize=False

)


# ==========================================
# Independently calculate expected
# normalized initial observations
# ==========================================

raw_observations = (
    env.get_observations().detach().clone()
)


initial_mean = raw_observations.mean(
    dim=0,
    keepdim=True
)


initial_std = raw_observations.std(
    dim=0,
    unbiased=False,
    keepdim=True
)


expected_normalized = (

    (raw_observations - initial_mean)

    / (initial_std + runner.obs_normalizer.eps)

)


assert runner.obs_normalizer.count.item() == 0


# ==========================================
# Capture actual first actor input
# ==========================================

captured = {}


def capture_first_input(module, inputs):

    if "first_input" not in captured:

        captured["first_input"] = (

            inputs[0].detach().cpu().clone()

        )


hook = (
    runner.alg.actor_critic.actor
    .register_forward_pre_hook(
        capture_first_input
    )
)


# ==========================================
# Execute short PPO training
# ==========================================

print("\nStarting T08c normalization validation")

print("Device:", env.device)

print("Dataset split:", env.split)

print("Parallel environments:", NUM_ENVS)

print("Learning iterations:", NUM_ITERATIONS)


try:

    runner.learn(NUM_ITERATIONS)

finally:

    hook.remove()

    if runner.writer is not None:

        runner.writer.close()


# ==========================================
# Test 1: Correct initial actor input
# ==========================================

assert "first_input" in captured


first_input = captured["first_input"]

expected = expected_normalized.cpu()


maximum_error = (

    first_input - expected

).abs().max().item()


print("\nMaximum normalization error:", maximum_error)


assert torch.allclose(

    first_input,

    expected,

    atol=1e-4,

    rtol=1e-4

)


assert not torch.allclose(

    first_input,

    raw_observations.cpu()

)


print("Test 1 PASSED: Initial observation normalized")


# ==========================================
# Test 2: Normalizer observation count
# ==========================================

expected_count = NUM_ENVS * (

    1 + NUM_ITERATIONS * STEPS_PER_ENV

)


actual_count = (

    runner.obs_normalizer.count.item()

)


print("\nExpected normalizer count:", expected_count)

print("Actual normalizer count:", actual_count)


assert actual_count == expected_count


print("Test 2 PASSED: Normalizer count correct")


# ==========================================
# Test 3: Training transition count
# ==========================================

expected_transitions = (

    BATCH_SIZE * NUM_ITERATIONS

)


assert runner.tot_timesteps == expected_transitions


print("Test 3 PASSED: Training transitions correct")


# ==========================================
# Test 4: Model stability
# ==========================================

assert all(

    torch.isfinite(parameter).all().item()

    for parameter

    in runner.alg.actor_critic.parameters()

)


print("Test 4 PASSED: Model parameters finite")


# ==========================================
# Test 5: Checkpoint verification
# ==========================================

checkpoint_path = (

    Path(runner.log_dir)

    / f"model_{runner.current_learning_iteration}.pt"

)


assert checkpoint_path.exists()


checkpoint = torch.load(

    checkpoint_path,

    map_location="cpu",

    weights_only=True

)


assert "obs_norm_state_dict" in checkpoint


print("Test 5 PASSED: Checkpoint saved")


# ==========================================
# Final summary
# ==========================================

print("\n" + "=" * 65)

print("T08c NORMALIZATION VALIDATION SUMMARY")

print("=" * 65)

print("Dataset split:", env.split)

print("First observation normalized: True")

print("Maximum normalization error:", maximum_error)

print("Expected normalizer count:", expected_count)

print("Actual normalizer count:", actual_count)

print("Training transitions:", runner.tot_timesteps)

print("Checkpoint:", checkpoint_path)

print("\nT08c NORMALIZATION VALIDATION PASSED")
