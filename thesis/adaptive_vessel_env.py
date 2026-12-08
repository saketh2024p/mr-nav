
import torch

from thesis.online_estimator import (
    OnlineDynamicsEstimator
)


class AdaptiveVesselEnv:

    def __init__(self, base_env):

        self.base = base_env

        assert base_env.num_obs == 77
        assert base_env.num_actor_input == 77
        assert base_env.num_critic_input == 77

        self.num_obs = 80
        self.num_actor_input = 80
        self.num_critic_input = 80

        self.estimator = OnlineDynamicsEstimator(
            base_env.num_envs,
            device=base_env.device
        )

    # ======================================
    # Delegate existing environment attributes
    # ======================================

    def __getattr__(self, name):

        return getattr(self.base, name)

    # ======================================
    # Combine navigation and dynamics features
    # ======================================

    def get_observations(self):

        raw = self.base.get_observations()

        estimates = self.estimator.estimate().to(raw)

        return torch.cat(
            (raw, estimates),
            dim=-1
        )

    # ======================================
    # Execute action and update estimator
    # ======================================

    @torch.no_grad()
    def step(self, actions):

        previous_pos = self.base.pos.clone()

        _, rewards, dones, extras = (
            self.base.step(actions)
        )

        done_mask = dones.bool().reshape(-1)

        valid = ~done_mask

        # Actual applied steering angle

        angles = self.base.actions[:, 0]

        # Velocity from observed displacement

        velocities = (
            self.base.pos - previous_pos
        ) / self.base.dt

        # Exclude transitions across resets

        self.estimator.update(
            angles,
            velocities,
            valid
        )

        # Clear estimator history for ended episodes

        self.estimator.reset(
            done_mask.nonzero(
                as_tuple=False
            ).flatten()
        )

        return (
            self.get_observations(),
            rewards,
            dones,
            extras
        )

    # ======================================
    # Support explicit environment resets
    # ======================================

    @torch.no_grad()
    def reset(self, reset_ids):

        ids = torch.as_tensor(
            reset_ids,
            device=self.base.device,
            dtype=torch.long
        )

        if ids.numel() == 0:
            return

        self.base.reset(ids)

        self.base.actions[ids] = 0
        self.base.last_actions[ids] = 0

        self.base.compute_observation()

        self.estimator.reset(ids)
