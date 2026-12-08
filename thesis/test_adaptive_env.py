
import random

import numpy as np
import torch

from cfg.vessel_env_cfg import VesselEnvCfg

from thesis.split_vessel_env import SplitVesselEnv

from thesis.adaptive_vessel_env import (
    AdaptiveVesselEnv
)


# ==========================================
# Configuration
# ==========================================

SEED = 42
NUM_ENVS = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(2)


# ==========================================
# Create adaptive environment
# ==========================================

env_cfg = VesselEnvCfg()

env_cfg.num_envs = NUM_ENVS

base = SplitVesselEnv(
    env_cfg,
    split="train",
    geometry_seed=42,
    randomize=True
)

env = AdaptiveVesselEnv(base)

prior = torch.tensor(
    [1.0, 0.0, 0.0],
    device=env.device
)

print("\nT09b Adaptive Environment Validation")

print("Device:", env.device)

print("Parallel environments:", env.num_envs)

print("Original observation size:", base.num_obs)

print("Adaptive observation size:", env.num_obs)


# ==========================================
# Test 1: Initial observations
# ==========================================

obs = env.get_observations()

assert obs.shape == (NUM_ENVS, 80)

assert env.num_actor_input == 80
assert env.num_critic_input == 80

assert torch.equal(
    obs[:, :77],
    base.get_observations()
)

assert torch.allclose(
    obs[:, 77:],
    prior.expand(NUM_ENVS, 3)
)

assert torch.all(
    env.estimator.count == 0
)

print(
    "\nTest 1 PASSED: "
    "80-dimensional observations and initial prior"
)


# ==========================================
# Independent batch estimator
# ==========================================

def batch_estimate(history):

    if not history:

        return np.array([1.0, 0.0, 0.0])

    A = []
    b = []

    for alpha, velocity in history:

        vx, vy = velocity

        A.extend([
            [2 * np.sin(alpha), 1, 0],
            [2 * np.cos(alpha), 0, 1]
        ])

        b.extend([vx, vy])

    R = np.diag(
        np.sqrt([1.92, 0.48, 0.48])
    )

    theta = np.linalg.lstsq(
        np.vstack((A, R)),
        np.concatenate((
            b,
            R @ np.array([1.0, 0.0, 0.0])
        )),
        rcond=None
    )[0]

    return np.clip(
        theta,
        [0.5, -1, -1],
        [1.5, 1, 1]
    )


# ==========================================
# Test integration across multiple steps
# ==========================================

histories = [
    [] for _ in range(NUM_ENVS)
]

max_velocity_error = 0.0

max_estimation_error = 0.0

forced_reset_verified = False

valid_transitions = 0


with torch.inference_mode():

    for step in range(12):

        previous_pos = base.pos.clone()

        previous_counts = (
            env.estimator.count.clone()
        )

        # Force one environment to time out

        if step == 5:

            base.step_counter[0] = (
                base.max_episode_length
            )

        # Include actions outside clipping bounds

        actions = (
            torch.rand(
                NUM_ENVS,
                env.num_actions,
                device=env.device
            ) * 8 - 4
        )

        obs, rewards, dones, extras = (
            env.step(actions)
        )

        done = dones.bool().reshape(-1)

        alive = ~done

        measured_velocities = (
            base.pos - previous_pos
        ) / base.dt

        applied_angles = base.actions[:, 0]

        valid_transitions += alive.sum().item()

        assert obs.shape == (NUM_ENVS, 80)

        assert torch.isfinite(obs).all()

        assert torch.equal(
            obs[:, :77],
            base.get_observations()
        )

        # Verify actual applied steering angles

        expected_angles = torch.clamp(
            actions[:, 0],
            -3.1415926,
            3.1415926
        )

        assert torch.allclose(
            applied_angles[alive],
            expected_angles[alive]
        )

        # Compare observed displacement with
        # simulator velocity for verification only

        if alive.any():

            error = (
                measured_velocities[alive]
                - base.vel[alive]
            ).abs().max().item()

            max_velocity_error = max(
                max_velocity_error,
                error
            )

        # Maintain independent episode histories

        for index in range(NUM_ENVS):

            if done[index]:

                histories[index].clear()

                assert (
                    env.estimator.count[index].item()
                    == 0
                )

                assert torch.allclose(
                    obs[index, 77:],
                    prior
                )

            else:

                histories[index].append((

                    applied_angles[index].item(),

                    measured_velocities[index]
                    .cpu().tolist()

                ))

                assert (
                    env.estimator.count[index].item()
                    == previous_counts[index].item() + 1
                )

            # Compare with independent batch estimate

            reference = batch_estimate(
                histories[index]
            )

            online = (
                obs[index, 77:].cpu().numpy()
            )

            estimation_error = np.max(
                np.abs(online - reference)
            )

            max_estimation_error = max(
                max_estimation_error,
                float(estimation_error)
            )

            assert np.allclose(
                online,
                reference,
                atol=2e-6,
                rtol=2e-6
            )

        # Verify forced reset isolation

        if step == 5:

            assert done[0].item()

            assert alive.any().item()

            forced_reset_verified = True

            print(
                "\nForced timeout at validation step:",
                step + 1
            )

            print(
                "Estimator counts before step:",
                previous_counts.tolist()
            )

            print(
                "Estimator counts after step:",
                env.estimator.count.tolist()
            )


# ==========================================
# Test 2: Displacement measurements
# ==========================================

assert valid_transitions > 0

assert max_velocity_error < 1e-4

print(
    "\nMaximum velocity measurement error:",
    max_velocity_error
)

print(
    "Test 2 PASSED: "
    "Position-derived velocity and applied action"
)


# ==========================================
# Test 3: Online estimation consistency
# ==========================================

assert max_estimation_error < 2e-6

print(
    "\nMaximum batch-reference error:",
    max_estimation_error
)

print(
    "Test 3 PASSED: "
    "Online simulator estimates match batch estimates"
)


# ==========================================
# Test 4: Reset isolation
# ==========================================

assert forced_reset_verified

print(
    "Test 4 PASSED: "
    "Independent resets and no cross-episode leakage"
)


# ==========================================
# Test 5: Bounded adaptive observations
# ==========================================

estimates = env.estimator.estimate()

assert torch.isfinite(estimates).all()

assert torch.all(
    estimates >= env.estimator.lower
)

assert torch.all(
    estimates <= env.estimator.upper
)

print(
    "Test 5 PASSED: "
    "Finite bounded adaptive observations"
)


# ==========================================
# Final summary
# ==========================================

print("\n" + "=" * 65)

print("T09b ADAPTIVE ENVIRONMENT SUMMARY")

print("=" * 65)

print("Original observation size:", base.num_obs)

print("Adaptive observation size:", env.num_obs)

print("Observation shape:", obs.shape)

print("Valid transitions:", valid_transitions)

print("Maximum velocity error:", max_velocity_error)

print("Maximum estimation error:", max_estimation_error)

print("Forced reset isolation:", forced_reset_verified)

print("\nCurrent estimated dynamics:")

print(estimates)

# Ground truth is displayed for diagnosis only

print("\nActual dynamics (diagnostic only):")

print(base.get_dynamics_parameters())

print("\nT09b ADAPTIVE ENVIRONMENT VALIDATION PASSED")
