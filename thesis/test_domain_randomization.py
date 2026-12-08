
import random

import numpy as np
import torch

from cfg.vessel_env_cfg import VesselEnvCfg

from thesis.domain_randomized_env import (
    DomainRandomizedVesselEnv
)


# ======================================
# Configuration
# ======================================

SEED = 42

NUM_ENVS = 8

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)


# ======================================
# Initialize randomized environment
# ======================================

env_cfg = VesselEnvCfg()

env_cfg.num_envs = NUM_ENVS


# Disable noise only for validation

env_cfg.noise_level = 0.0


env = DomainRandomizedVesselEnv(
    env_cfg
)


print("\nT08a Environment Validation")

print("Device:", env.device)

print("Number of environments:", env.num_envs)

print("Observation shape:", env.get_observations().shape)


# ======================================
# Test 1: Parameter initialization
# ======================================

initial_parameters = (
    env.get_dynamics_parameters().clone()
)

print("\nInitial dynamics parameters:")

print(initial_parameters)

assert initial_parameters.shape == (
    NUM_ENVS, 3
)

assert torch.all(
    initial_parameters[:, 0] >= 0.5
)

assert torch.all(
    initial_parameters[:, 0] <= 1.5
)

assert torch.all(
    initial_parameters[:, 1:] >= -1.0
)

assert torch.all(
    initial_parameters[:, 1:] <= 1.0
)

assert torch.unique(
    initial_parameters,
    dim=0
).shape[0] == NUM_ENVS

print("\nTest 1 PASSED: Independent parameters")


# ======================================
# Test 2: Automatic episode reset
# ======================================

# Force environment zero to time out

env.step_counter[0] = env.max_episode_length


actions = torch.zeros(
    (NUM_ENVS, env.num_actions),
    device=env.device,
)


with torch.inference_mode():

    obs, rewards, dones, extras = (
        env.step(actions)
    )


updated_parameters = (
    env.get_dynamics_parameters().clone()
)

done_mask = dones.bool().flatten()

alive_mask = ~done_mask


assert done_mask[0].item()

assert alive_mask.any().item()


print("\nFinished environments:")

print(done_mask.nonzero().flatten().tolist())


print("\nParameters before reset:")

print(initial_parameters)


print("\nParameters after reset:")

print(updated_parameters)


# Finished environments must be randomized

changed = (
    updated_parameters[done_mask]
    != initial_parameters[done_mask]
).any(dim=1)

assert changed.all().item()


# Other environments must remain unchanged

assert torch.equal(
    initial_parameters[alive_mask],
    updated_parameters[alive_mask],
)

print(
    "\nTest 2 PASSED: "
    "Only finished environments randomized"
)


# ======================================
# Test 3: Verify dynamics equations
# ======================================

alpha = env.actions[alive_mask, 0]

k = initial_parameters[alive_mask, 0]

ux = initial_parameters[alive_mask, 1]

uy = initial_parameters[alive_mask, 2]


expected_vx = (
    env.mu * env.frequency
    * k * torch.sin(alpha)
    + ux
)

expected_vy = (
    env.mu * env.frequency
    * k * torch.cos(alpha)
    + uy
)


expected_velocity = torch.stack(
    (expected_vx, expected_vy),
    dim=1,
)


actual_velocity = env.vel[alive_mask]

max_error = (
    expected_velocity - actual_velocity
).abs().max().item()


print(
    "\nMaximum dynamics error:",
    max_error
)

assert torch.allclose(
    expected_velocity,
    actual_velocity,
    atol=1e-6,
)

print("Test 3 PASSED: Correct dynamics")


# ======================================
# Test 4: Observation consistency
# ======================================

returned_obs = obs.clone()

env.compute_observation()

assert returned_obs.shape == (
    NUM_ENVS, 77
)

assert torch.allclose(
    returned_obs,
    env.get_observations(),
    atol=1e-6,
)

assert torch.isfinite(returned_obs).all()

assert torch.all(
    env.actions[done_mask] == 0
)

print("Test 4 PASSED: Valid observations")


# ======================================
# Test 5: Nominal configuration
# ======================================

nominal_env = DomainRandomizedVesselEnv(
    env_cfg,
    randomize=False,
)

nominal_parameters = (
    nominal_env.get_dynamics_parameters()
)


assert torch.all(
    nominal_parameters[:, 0] == 1.0
)

assert torch.all(
    nominal_parameters[:, 1:] == 0.0
)

print("Test 5 PASSED: Nominal configuration")


print("\n" + "=" * 60)

print("T08a ENVIRONMENT VALIDATION PASSED")

print("=" * 60)
