
import random
from types import SimpleNamespace

import numpy as np
import torch

from cfg.vessel_env_cfg import VesselEnvCfg

from thesis.split_vessel_env import SplitVesselEnv

from alg.rollout_storage import RolloutStorage


# ==========================================
# Configuration
# ==========================================

SEED = 42
NUM_ENVS = 4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("\nT08c Timeout Handling Validation")


# ==========================================
# Test 1: Simulator timeout behavior
# ==========================================

env_cfg = VesselEnvCfg()

env_cfg.num_envs = NUM_ENVS

# Disable noise only for validation

env_cfg.noise_level = 0.0

env = SplitVesselEnv(
    env_cfg,
    split="train",
    geometry_seed=42,
    randomize=True
)

print("\nDevice:", env.device)

print(
    "Maximum episode length:",
    env.max_episode_length
)

print("Timestep:", env.dt)


# Set all counters to the configured limit

env.step_counter.fill_(
    env.max_episode_length
)

env.check_termination()

alive_at_limit = (
    ~env.reset_buffer.bool()
).sum().item()

print(
    "Alive environments at exact limit:",
    alive_at_limit
)

assert alive_at_limit > 0


# Execute one more simulation step

actions = torch.zeros(
    (NUM_ENVS, env.num_actions),
    device=env.device
)

with torch.inference_mode():

    obs, rewards, dones, extras = (
        env.step(actions)
    )

assert dones.bool().all().item()

print(
    "Finished environments after next step:",
    dones.bool().sum().item()
)

print(
    "Actual timeout step:",
    env.max_episode_length + 1
)

print(
    "Actual timeout duration:",
    (env.max_episode_length + 1) * env.dt
)

print("Test 1 PASSED: Timeout boundary")


# ==========================================
# Test 2: Terminal timeout convention
# ==========================================

assert "time_outs" not in extras

print(
    "\nTest 2 PASSED: "
    "No timeout-specific bootstrapping flag"
)


# ==========================================
# Test 3: Reset observation consistency
# ==========================================

returned_obs = obs.clone()

env.compute_observation()

assert torch.allclose(
    returned_obs,
    env.get_observations(),
    atol=1e-6
)

assert torch.isfinite(
    returned_obs
).all().item()

assert returned_obs.shape == (
    NUM_ENVS, 77
)

print(
    "Test 3 PASSED: "
    "Reset observations consistent"
)


# ==========================================
# Test 4: Actual PPO return calculation
# ==========================================

def calculate_test_returns(
    third_reward,
    third_value,
    last_value
):

    # Three transitions containing
    # an episode boundary at transition 2

    storage = SimpleNamespace(

        num_transitions_per_env=3,

        rewards=torch.tensor(
            [1.0, 2.0, third_reward]
        ).reshape(3, 1, 1),

        values=torch.tensor(
            [10.0, 20.0, third_value]
        ).reshape(3, 1, 1),

        dones=torch.tensor(
            [0, 1, 0],
            dtype=torch.uint8
        ).reshape(3, 1, 1),

        returns=torch.zeros(3, 1, 1)

    )

    last_values = torch.tensor(
        [[last_value]]
    )

    # Use the original storage implementation

    RolloutStorage.compute_returns(
        storage,
        last_values,
        gamma=0.9,
        lam=0.95
    )

    return storage.returns.flatten()


original_returns = calculate_test_returns(
    third_reward=3.0,
    third_value=30.0,
    last_value=40.0
)

expected_returns = torch.tensor([
    3.61,
    2.0,
    39.0
])

print("\nExpected returns:", expected_returns)

print("Actual returns:", original_returns)

assert torch.allclose(
    original_returns,
    expected_returns,
    atol=1e-5
)

print(
    "Test 4 PASSED: "
    "Correct terminal return calculation"
)


# ==========================================
# Test 5: Cross-episode isolation
# ==========================================

modified_returns = calculate_test_returns(
    third_reward=100.0,
    third_value=300.0,
    last_value=400.0
)

print(
    "\nOriginal returns:",
    original_returns
)

print(
    "Modified next-episode returns:",
    modified_returns
)


# Changing the next episode must not
# affect the previous episode's returns

assert torch.allclose(
    original_returns[:2],
    modified_returns[:2],
    atol=1e-5
)

assert not torch.allclose(
    original_returns[2:],
    modified_returns[2:]
)

print(
    "Test 5 PASSED: "
    "No cross-episode return propagation"
)


# ==========================================
# Final summary
# ==========================================

print("\n" + "=" * 65)

print("T08c TIMEOUT HANDLING SUMMARY")

print("=" * 65)

print("Timeout boundary: PASSED")

print("Terminal timeout convention: PASSED")

print("Reset observations: PASSED")

print("PPO return calculation: PASSED")

print("Cross-episode isolation: PASSED")

print("\nT08c TIMEOUT HANDLING VALIDATION PASSED")
