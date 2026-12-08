
import random

import numpy as np
import torch

from cfg.vessel_env_cfg import VesselEnvCfg

from thesis.split_vessel_env import SplitVesselEnv

from thesis.dynamics_control_env import (
    OracleVesselEnv,
    ConstantPriorVesselEnv
)


def validate(wrapper):

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    cfg = VesselEnvCfg()

    cfg.num_envs = 8

    base = SplitVesselEnv(
        cfg,
        split="train",
        geometry_seed=42,
        randomize=True
    )

    env = wrapper(base)

    trace = []

    # Verify observation correctness

    def check(obs):

        assert obs.shape == (8, 80)

        assert env.num_actor_input == 80
        assert env.num_critic_input == 80

        assert base.num_obs == 77

        assert torch.isfinite(obs).all()

        assert torch.equal(
            obs[:, :77],
            base.get_observations()
        )

        if wrapper is OracleVesselEnv:

            expected = (
                base.get_dynamics_parameters()
                .to(obs)
            )

        else:

            expected = obs.new_tensor(
                [1., 0., 0.]
            ).expand(8, 3)

        assert torch.equal(
            obs[:, 77:],
            expected
        )

    # Verify initial observations

    check(env.get_observations())

    initial = (
        base.get_dynamics_parameters()
        .clone()
    )

    assert not torch.allclose(
        initial,
        initial.new_tensor(
            [1., 0., 0.]
        ).expand_as(initial)
    )

    # Execute matched simulator steps

    for step in range(12):

        # Force an independent episode timeout

        if step == 5:

            base.step_counter[0] = (
                base.max_episode_length
            )

        previous = (
            base.get_dynamics_parameters()
            .clone()
        )

        actions = torch.rand(
            8,
            env.num_actions,
            device=env.device
        ) * 8 - 4

        obs, rewards, dones, extras = (
            env.step(actions)
        )

        done = dones.bool().reshape(-1)

        check(obs)

        current = (
            base.get_dynamics_parameters()
        )

        # Surviving episodes must retain dynamics

        assert torch.equal(
            current[~done],
            previous[~done]
        )

        # Verify forced reset

        if step == 5:

            assert done[0].item()

            assert (~done).any().item()

            assert not torch.equal(
                current[0],
                previous[0]
            )

        # Preserve simulator outputs for comparison

        trace.append(
            tuple(
                x.detach().cpu().clone()
                for x in (
                    obs[:, :77],
                    rewards,
                    dones,
                    current,
                    base.pos
                )
            )
        )

    # Verify explicit independent reset

    previous = (
        base.get_dynamics_parameters()
        .clone()
    )

    env.reset(
        torch.tensor(
            [0],
            device=env.device
        )
    )

    check(env.get_observations())

    assert torch.equal(
        base.get_dynamics_parameters()[1:],
        previous[1:]
    )

    assert not torch.equal(
        base.get_dynamics_parameters()[0],
        previous[0]
    )

    print(
        wrapper.__name__,
        "PASSED: observations and independent resets"
    )

    return trace


def main():

    torch.set_num_threads(2)

    with torch.no_grad():

        oracle = validate(
            OracleVesselEnv
        )

        prior = validate(
            ConstantPriorVesselEnv
        )

    # Verify wrappers do not change simulation physics

    for a, b in zip(oracle, prior):

        assert all(
            torch.equal(x, y)
            for x, y in zip(a, b)
        )

    print(
        "Matched simulator trajectories: PASSED"
    )

    print(
        "\nT10a CONTROL ENVIRONMENT VALIDATION PASSED"
    )


if __name__ == "__main__":

    main()
