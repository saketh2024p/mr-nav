
import torch

from experiments.extended_vessel_env import ExtendedVesselEnv


class DomainRandomizedVesselEnv(ExtendedVesselEnv):

    def __init__(
        self,
        env_cfg,
        randomize=True,
        k_range=(0.5, 1.5),
        flow_x_range=(-1.0, 1.0),
        flow_y_range=(-1.0, 1.0),
    ):

        self.randomize = randomize

        self.k_range = k_range

        self.flow_x_range = flow_x_range

        self.flow_y_range = flow_y_range

        super().__init__(
            env_cfg,
            flow_x=0.0,
            flow_y=0.0,
            actuation_strength=1.0,
            strength_range=None,
        )

        # Initialize observations after LiDAR setup
        self.actions.zero_()

        self.compute_observation()


    # ======================================
    # Create individual dynamics buffers
    # ======================================

    def _init_buffers(self):

        super()._init_buffers()

        self.flow_x = torch.zeros(
            self.num_envs,
            dtype=torch.float32,
            device=self.device,
        )

        self.flow_y = torch.zeros(
            self.num_envs,
            dtype=torch.float32,
            device=self.device,
        )


    # ======================================
    # Randomize dynamics when episodes reset
    # ======================================

    def reset(self, reset_ids):

        super().reset(reset_ids)

        if len(reset_ids) == 0:

            return


        if not self.randomize:

            self.actuation_multiplier[reset_ids] = 1.0

            self.flow_x[reset_ids] = 0.0

            self.flow_y[reset_ids] = 0.0

            return


        samples = torch.rand(
            (len(reset_ids), 3),
            device=self.device,
        )


        # Random actuation strength

        k_low, k_high = self.k_range

        self.actuation_multiplier[reset_ids] = (
            k_low
            + (k_high - k_low) * samples[:, 0]
        )


        # Random background flow X

        ux_low, ux_high = self.flow_x_range

        self.flow_x[reset_ids] = (
            ux_low
            + (ux_high - ux_low) * samples[:, 1]
        )


        # Random background flow Y

        uy_low, uy_high = self.flow_y_range

        self.flow_y[reset_ids] = (
            uy_low
            + (uy_high - uy_low) * samples[:, 2]
        )


    # ======================================
    # Execute simulation step
    # ======================================

    def step(self, actions):

        obs, rewards, dones, extras = (
            super().step(actions)
        )


        # Identify environments that have reset

        reset_ids = (
            dones.nonzero(as_tuple=False)
            .flatten()
        )


        if len(reset_ids) > 0:

            # Clear previous episode actions

            self.actions[reset_ids] = 0.0

            self.last_actions[reset_ids] = 0.0


            # Refresh observations after reset

            self.compute_observation()


        return (
            self.get_observations(),
            rewards,
            dones,
            extras,
        )


    # ======================================
    # Retrieve dynamics for evaluation
    # ======================================

    def get_dynamics_parameters(self):

        return torch.stack(
            (
                self.actuation_multiplier,
                self.flow_x,
                self.flow_y,
            ),
            dim=1,
        )
