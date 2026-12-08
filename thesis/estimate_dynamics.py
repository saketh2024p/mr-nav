
import numpy as np


def estimate_dynamics(actions, velocities):

    actions = np.asarray(actions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)

    if actions.ndim != 1:
        raise ValueError("Actions must be a 1D array.")

    if velocities.shape != (len(actions), 2):
        raise ValueError("Each action must have an x and y velocity.")

    A = []
    b = []

    for alpha, velocity in zip(actions, velocities):

        vx, vy = velocity

        A.append([2 * np.sin(alpha), 1, 0])
        A.append([2 * np.cos(alpha), 0, 1])

        b.append(vx)
        b.append(vy)

    A = np.asarray(A)
    b = np.asarray(b)

    parameters, residuals, rank, singular_values = (
        np.linalg.lstsq(A, b, rcond=None)
    )

    if rank < 3:
        raise ValueError(
            "Insufficient information to identify "
            "all three dynamics parameters."
        )

    return parameters


if __name__ == "__main__":

    actions = [0, np.pi / 2]

    velocities = [
        [1.0, 1.5],
        [2.5, 0.0]
    ]

    k, ux, uy = estimate_dynamics(
        actions,
        velocities
    )

    print(f"Estimated actuation strength: {k:.4f}")
    print(f"Estimated background flow X: {ux:.4f}")
    print(f"Estimated background flow Y: {uy:.4f}")
