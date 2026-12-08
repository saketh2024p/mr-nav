
import random

import numpy as np
import torch

from cfg.vessel_env_cfg import VesselEnvCfg

from thesis.split_vessel_env import (
    SplitVesselEnv
)

from thesis.gru_adaptive_vessel_env import (
    GRUAdaptiveVesselEnv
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
# Initialize environment
# ==========================================

env_cfg = VesselEnvCfg()

env_cfg.num_envs = NUM_ENVS

base = SplitVesselEnv(

    env_cfg,

    split="train",

    geometry_seed=42,

    randomize=True

)

env = GRUAdaptiveVesselEnv(base)

estimator = env.estimator

prior = estimator.prior

initial_weights = {

    name: value.detach().clone()

    for name, value

    in estimator.model.state_dict().items()

}

print("\nT09d GRU Adaptive Environment Validation")

print("Device:", env.device)

print("Parallel environments:", NUM_ENVS)

print("Original observation size:", base.num_obs)

print("GRU adaptive observation size:", env.num_obs)


# ==========================================
# Test 1: Initial observation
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
    estimator.hidden == 0
)

assert torch.all(
    estimator.count == 0
)

print(
    "\nTest 1 PASSED: "
    "Initial observations and recurrent memory"
)


# ==========================================
# Test simulator integration
# ==========================================

histories = [
    [] for _ in range(NUM_ENVS)
]

max_velocity_error = 0.0

max_streaming_error = 0.0

valid_transitions = 0

forced_reset_verified = False


with torch.no_grad():

    for step in range(12):

        previous_pos = base.pos.clone()

        previous_counts = estimator.count.clone()

        # Force environment 0 to terminate

        if step == 5:

            base.step_counter[0] = (
                base.max_episode_length
            )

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

        valid_transitions += alive.sum().item()

        assert obs.shape == (NUM_ENVS, 80)

        assert torch.isfinite(obs).all()

        assert torch.equal(
            obs[:, :77],
            base.get_observations()
        )

        # Position-derived velocities

        velocities = (
            base.pos - previous_pos
        ) / base.dt

        # Actual applied steering

        angles = base.actions[:, 0]

        expected_angles = torch.clamp(
            actions[:, 0],
            -torch.pi,
            torch.pi
        )

        assert torch.allclose(
            angles[alive],
            expected_angles[alive]
        )

        if alive.any():

            velocity_error = (

                velocities[alive]

                - base.vel[alive]

            ).abs().max().item()

            max_velocity_error = max(
                max_velocity_error,
                velocity_error
            )

        # Reconstruct independent histories

        for index in range(NUM_ENVS):

            if done[index]:

                histories[index].clear()

                assert (
                    estimator.count[index].item()
                    == 0
                )

                assert torch.all(
                    estimator.hidden[:, index, :]
                    == 0
                )

                assert torch.allclose(
                    obs[index, 77:],
                    prior
                )

                continue

            feature = torch.cat((

                angles[index].sin().reshape(1),

                angles[index].cos().reshape(1),

                velocities[index]

            ))

            histories[index].append(
                feature.clone()
            )

            assert (

                estimator.count[index].item()

                == previous_counts[index].item() + 1

            )

            # Independent full-history inference

            sequence = torch.stack(

                histories[index]

            ).unsqueeze(0)

            predictions, _ = estimator.model(
                sequence
            )

            reference = torch.clamp(

                predictions[0, -1],

                min=estimator.lower,

                max=estimator.upper

            )

            streaming = obs[index, 77:]

            error = (

                streaming - reference

            ).abs().max().item()

            max_streaming_error = max(
                max_streaming_error,
                error
            )

            assert torch.allclose(

                streaming,

                reference,

                atol=1e-5,

                rtol=0

            )

        # Verify independent automatic reset

        if step == 5:

            assert done[0].item()

            assert alive.any().item()

            forced_reset_verified = True

            print(
                "\nForced timeout at step:",
                step + 1
            )

            print(
                "Counts before step:",
                previous_counts.tolist()
            )

            print(
                "Counts after step:",
                estimator.count.tolist()
            )


# ==========================================
# Test 2: Measurement correctness
# ==========================================

assert valid_transitions > 0

assert max_velocity_error < 1e-4

print(
    "\nTest 2 PASSED: "
    "Position-derived measurements"
)


# ==========================================
# Test 3: Streaming inference correctness
# ==========================================

assert max_streaming_error < 1e-5

print(
    "Test 3 PASSED: "
    "Streaming versus full-history inference"
)


# ==========================================
# Test 4: Automatic reset isolation
# ==========================================

assert forced_reset_verified

print(
    "Test 4 PASSED: "
    "Independent automatic reset"
)


# ==========================================
# Test 5: Explicit reset isolation
# ==========================================

previous_hidden = estimator.hidden.clone()

previous_counts = estimator.count.clone()

env.reset(
    torch.tensor(
        [0],
        device=env.device
    )
)

assert torch.all(
    estimator.hidden[:, 0, :] == 0
)

assert estimator.count[0].item() == 0

assert torch.equal(

    estimator.hidden[:, 1:, :],

    previous_hidden[:, 1:, :]

)

assert torch.equal(

    estimator.count[1:],

    previous_counts[1:]

)

obs = env.get_observations()

assert torch.allclose(
    obs[0, 77:],
    prior
)

print(
    "Test 5 PASSED: "
    "Independent explicit reset"
)


# ==========================================
# Test 6: Frozen GRU verification
# ==========================================

assert not estimator.model.training

assert not any(

    p.requires_grad

    for p in estimator.model.parameters()

)

assert all(

    torch.equal(

        value,

        initial_weights[name]

    )

    for name, value

    in estimator.model.state_dict().items()

)

print(
    "Test 6 PASSED: "
    "GRU weights remain frozen"
)


# ==========================================
# Test 7: Bounded observations
# ==========================================

estimates = estimator.estimate()

assert torch.isfinite(estimates).all()

assert torch.all(
    estimates >= estimator.lower
)

assert torch.all(
    estimates <= estimator.upper
)

print(
    "Test 7 PASSED: "
    "Finite bounded estimates"
)


# ==========================================
# Final summary
# ==========================================

print("\n" + "=" * 65)

print("T09d GRU ADAPTIVE ENVIRONMENT SUMMARY")

print("=" * 65)

print("Original observation size:", base.num_obs)

print("Adaptive observation size:", env.num_obs)

print("Observation shape:", obs.shape)

print("Valid transitions:", valid_transitions)

print("Maximum velocity error:", max_velocity_error)

print("Maximum streaming error:", max_streaming_error)

print("Forced reset isolation:", forced_reset_verified)

print("Frozen GRU weights: PASSED")

print("\nCurrent estimated dynamics:")

print(estimates)

print("\nActual dynamics (diagnostic only):")

print(base.get_dynamics_parameters())

print(
    "\nT09d GRU ADAPTIVE ENVIRONMENT VALIDATION PASSED"
)
