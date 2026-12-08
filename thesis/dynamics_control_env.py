
import torch


class DynamicsControlEnv:

    def __init__(self, base_env, oracle):

        self.base = base_env

        self.oracle = oracle

        assert base_env.num_obs == 77
        assert base_env.num_actor_input == 77
        assert base_env.num_critic_input == 77

        self.num_obs = 80
        self.num_actor_input = 80
        self.num_critic_input = 80

    def __getattr__(self, name):

        return getattr(self.base, name)

    def get_observations(self):

        raw = self.base.get_observations()

        if self.oracle:

            dynamics = (
                self.base.get_dynamics_parameters()
                .to(raw)
            )

        else:

            dynamics = raw.new_tensor(
                [1.0, 0.0, 0.0]
            ).expand(
                self.base.num_envs, 3
            )

        return torch.cat(
            (raw, dynamics),
            dim=-1
        )

    @torch.no_grad()
    def step(self, actions):

        _, rewards, dones, extras = (
            self.base.step(actions)
        )

        return (
            self.get_observations(),
            rewards,
            dones,
            extras
        )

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


class OracleVesselEnv(DynamicsControlEnv):

    def __init__(self, base_env):

        super().__init__(
            base_env,
            oracle=True
        )


class ConstantPriorVesselEnv(DynamicsControlEnv):

    def __init__(self, base_env):

        super().__init__(
            base_env,
            oracle=False
        )
