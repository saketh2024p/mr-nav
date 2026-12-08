
import torch

from thesis.train_gru_multigeometry import (
    MultiGeometryGRU
)


DEFAULT_CHECKPOINT = (
    "thesis/results/T09d_gru_training/best_gru.pt"
)


class OnlineGRUEstimator:

    def __init__(
        self,
        num_envs,
        device="cpu",
        checkpoint_path=DEFAULT_CHECKPOINT
    ):

        self.num_envs = num_envs
        self.device = torch.device(device)

        # Load supervised GRU checkpoint

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["input_size"] == 4
        assert checkpoint["hidden_size"] == 32
        assert checkpoint["output_size"] == 3
        assert checkpoint["num_layers"] == 1

        self.model = MultiGeometryGRU(
            hidden_size=checkpoint["hidden_size"]
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)

        self.model.eval()

        self.model.requires_grad_(False)

        # Independent recurrent memory

        self.hidden = torch.zeros(
            1,
            num_envs,
            checkpoint["hidden_size"],
            device=self.device
        )

        self.count = torch.zeros(
            num_envs,
            dtype=torch.long,
            device=self.device
        )

        self.prior = torch.tensor(
            [1.0, 0.0, 0.0],
            device=self.device
        )

        self.lower = torch.tensor(
            [0.5, -1.0, -1.0],
            device=self.device
        )

        self.upper = torch.tensor(
            [1.5, 1.0, 1.0],
            device=self.device
        )


    # ======================================
    # Independent episode resets
    # ======================================

    @torch.no_grad()
    def reset(self, env_ids):

        self.hidden[:, env_ids, :] = 0

        self.count[env_ids] = 0


    # ======================================
    # Update using prepared GRU features
    # ======================================

    @torch.no_grad()
    def update_features(
        self,
        features,
        valid=None
    ):

        features = features.to(
            device=self.device,
            dtype=torch.float32
        )

        if features.shape != (self.num_envs, 4):

            raise ValueError(
                "Unexpected GRU feature shape"
            )

        if valid is None:

            valid = torch.ones_like(
                self.count,
                dtype=torch.bool
            )

        else:

            valid = valid.to(
                device=self.device,
                dtype=torch.bool
            )

        if valid.shape != (self.num_envs,):

            raise ValueError(
                "Unexpected validity mask shape"
            )

        features = torch.where(
            valid[:, None],
            features,
            0.0
        )

        # Process only one new timestep

        _, candidate_hidden = self.model.gru(
            features.unsqueeze(1),
            self.hidden
        )

        # Preserve hidden state of invalid rows

        self.hidden = torch.where(
            valid[None, :, None],
            candidate_hidden,
            self.hidden
        )

        self.count += valid.long()


    # ======================================
    # Update from measured angle and velocity
    # ======================================

    @torch.no_grad()
    def update(
        self,
        angles,
        velocities,
        valid=None
    ):

        angles = angles.reshape(-1).to(
            device=self.device,
            dtype=torch.float32
        )

        velocities = velocities.to(
            device=self.device,
            dtype=torch.float32
        )

        assert angles.shape == (
            self.num_envs,
        )

        assert velocities.shape == (
            self.num_envs, 2
        )

        features = torch.cat(

            (
                angles.sin().unsqueeze(-1),

                angles.cos().unsqueeze(-1),

                velocities
            ),

            dim=-1
        )

        self.update_features(
            features,
            valid
        )


    # ======================================
    # Return current bounded estimate
    # ======================================

    @torch.no_grad()
    def estimate(self):

        predictions = self.model.head(
            self.hidden[-1]
        )

        predictions = torch.clamp(
            predictions,
            min=self.lower,
            max=self.upper
        )

        # Use prior before any observations

        return torch.where(
            self.count[:, None] > 0,
            predictions,
            self.prior
        )
