
import torch


class OnlineDynamicsEstimator:
    """Per-environment cumulative, prior-regularized least squares."""

    def __init__(
        self,
        num_envs,
        device="cpu",
        dtype=torch.float64
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dtype = dtype

        def tensor(values):
            return torch.tensor(
                values,
                device=self.device,
                dtype=dtype
            )

        self.prior = tensor([1.0, 0.0, 0.0])
        self.lower = tensor([0.5, -1.0, -1.0])
        self.upper = tensor([1.5, 1.0, 1.0])

        self.precision = torch.diag(
            tensor([1.92, 0.48, 0.48])
        )

        self.prior_rhs = self.precision @ self.prior

        self.gram = torch.zeros(
            num_envs, 3, 3,
            device=self.device,
            dtype=dtype
        )

        self.rhs = torch.zeros(
            num_envs, 3,
            device=self.device,
            dtype=dtype
        )

        self.count = torch.zeros(
            num_envs,
            device=self.device,
            dtype=torch.long
        )

    @torch.no_grad()
    def reset(self, env_ids):

        self.gram[env_ids] = 0
        self.rhs[env_ids] = 0
        self.count[env_ids] = 0

    @torch.no_grad()
    def update(
        self,
        angles,
        velocities,
        valid=None
    ):

        angles = angles.reshape(-1).to(
            device=self.device,
            dtype=self.dtype
        )

        velocities = velocities.to(
            device=self.device,
            dtype=self.dtype
        )

        if (
            angles.shape != (self.num_envs,)
            or velocities.shape != (self.num_envs, 2)
        ):
            raise ValueError(
                "Unexpected angle or velocity shape"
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

        ones = torch.ones_like(angles)
        zeros = torch.zeros_like(angles)

        row_x = torch.stack(
            (2 * angles.sin(), ones, zeros),
            dim=-1
        )

        row_y = torch.stack(
            (2 * angles.cos(), zeros, ones),
            dim=-1
        )

        A = torch.stack(
            (row_x, row_y),
            dim=1
        )

        # Exclude invalid and terminal transitions

        A = torch.where(
            valid[:, None, None],
            A,
            0.0
        )

        velocities = torch.where(
            valid[:, None],
            velocities,
            0.0
        )

        At = A.transpose(1, 2)

        self.gram += At @ A

        self.rhs += (
            At @ velocities.unsqueeze(-1)
        ).squeeze(-1)

        self.count += valid.long()

    @torch.no_grad()
    def estimate(self):

        theta = torch.linalg.solve(

            self.gram + self.precision,

            (
                self.rhs + self.prior_rhs
            ).unsqueeze(-1)

        ).squeeze(-1)

        return torch.clamp(
            theta,
            min=self.lower,
            max=self.upper
        )


# ==========================================
# Independent estimator validation
# ==========================================

def self_test():

    import numpy as np

    torch.manual_seed(42)

    estimator = OnlineDynamicsEstimator(3)

    prior = torch.tensor(
        [1.0, 0.0, 0.0],
        dtype=estimator.dtype
    )

    assert torch.allclose(
        estimator.estimate(),
        prior.expand(3, 3)
    )

    print(
        "Test 1 PASSED: Prior at initialization"
    )

    true = torch.tensor([
        [0.75, 0.4, -0.2],
        [1.2, -0.3, 0.7],
        [0.9, 0.1, 0.2]
    ])

    histories = [[], [], []]

    max_error = 0.0

    for step in range(100):

        angles = (
            torch.rand(3) * 2 - 1
        ) * torch.pi

        # Second environment uses constant steering

        angles[1] = 0.2

        velocities = (

            2 * true[:, :1]

            * torch.stack(
                (angles.sin(), angles.cos()),
                dim=1
            )

            + true[:, 1:]

        )

        valid = torch.tensor([
            True,
            True,
            step < 20
        ])

        estimator.update(
            angles,
            velocities,
            valid
        )

        for i in range(3):

            if valid[i]:

                histories[i].append((
                    angles[i].item(),
                    velocities[i].tolist()
                ))

        # Compare online estimates against
        # independent batch least squares

        if step + 1 in (1, 5, 20, 100):

            online = estimator.estimate().numpy()

            R = np.diag(
                np.sqrt([1.92, 0.48, 0.48])
            )

            for i, history in enumerate(histories):

                A, b = [], []

                for alpha, (vx, vy) in history:

                    A.extend([
                        [2 * np.sin(alpha), 1, 0],
                        [2 * np.cos(alpha), 0, 1]
                    ])

                    b.extend([vx, vy])

                reference = np.linalg.lstsq(

                    np.vstack((A, R)),

                    np.concatenate((
                        b,
                        R @ np.array([1., 0., 0.])
                    )),

                    rcond=None

                )[0]

                reference = np.clip(
                    reference,
                    [0.5, -1, -1],
                    [1.5, 1, 1]
                )

                max_error = max(

                    max_error,

                    float(np.max(
                        np.abs(online[i] - reference)
                    ))

                )

                assert np.allclose(
                    online[i],
                    reference,
                    atol=1e-8,
                    rtol=1e-8
                )

    estimates = estimator.estimate()

    print(
        "Maximum batch-reference error:",
        max_error
    )

    print(
        "Test 2 PASSED: "
        "Online and batch estimates match"
    )

    assert torch.isfinite(estimates).all()

    assert torch.all(
        estimates >= estimator.lower
    )

    assert torch.all(
        estimates <= estimator.upper
    )

    print(
        "Test 3 PASSED: Finite bounded estimates, "
        "even with constant steering"
    )

    assert estimator.count.tolist() == [
        100, 100, 20
    ]

    assert torch.allclose(
        estimates[0],
        true[0].to(estimator.dtype),
        atol=0.02
    )

    print(
        "Test 4 PASSED: Masked updates "
        "and informative noiseless recovery"
    )

    estimator.reset(
        torch.tensor([0, 2])
    )

    after = estimator.estimate()

    assert estimator.count.tolist() == [
        0, 100, 0
    ]

    assert torch.allclose(
        after[[0, 2]],
        prior.expand(2, 3)
    )

    assert torch.equal(
        after[1],
        estimates[1]
    )

    print(
        "Test 5 PASSED: Independent episode reset"
    )

    print(
        "\nT09a ONLINE ESTIMATOR VALIDATION PASSED"
    )


if __name__ == "__main__":

    self_test()
