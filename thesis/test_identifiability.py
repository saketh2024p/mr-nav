
import numpy as np

from thesis.estimate_dynamics import estimate_dynamics


# True dynamics parameters
true_k = 0.75
true_ux = 1.0
true_uy = 0.0

actual = np.array([true_k, true_ux, true_uy])

# Experimental configuration
num_observations = 100
noise_std = 0.4

rng = np.random.default_rng(42)

# Use the same noise across all scenarios
noise = rng.normal(
    0, noise_std, (num_observations, 2)
)

scenarios = {
    "A - Constant steering": np.zeros(
        num_observations
    ),

    "B - Limited steering": np.linspace(
        -np.pi / 36,
        np.pi / 36,
        num_observations
    ),

    "C - Full steering variation": np.linspace(
        -np.pi,
        np.pi,
        num_observations
    )
}


for name, actions in scenarios.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    vx = (
        2 * true_k * np.sin(actions)
        + true_ux
        + noise[:, 0]
    )

    vy = (
        2 * true_k * np.cos(actions)
        + true_uy
        + noise[:, 1]
    )

    velocities = np.column_stack((vx, vy))

    # Construct the design matrix
    A = []

    for alpha in actions:
        A.append([2 * np.sin(alpha), 1, 0])
        A.append([2 * np.cos(alpha), 0, 1])

    A = np.asarray(A)

    rank = np.linalg.matrix_rank(A)
    condition_number = np.linalg.cond(A)

    print(f"Matrix rank: {rank}")
    print(f"Condition number: {condition_number:.4f}")

    try:

        estimated = estimate_dynamics(
            actions,
            velocities
        )

        errors = np.abs(estimated - actual)

        names = [
            "Actuation strength",
            "Flow X",
            "Flow Y"
        ]

        for i, parameter in enumerate(names):

            print(f"\n{parameter}")
            print(f"Actual:    {actual[i]:.4f}")
            print(f"Estimated: {estimated[i]:.4f}")
            print(f"Error:     {errors[i]:.4f}")

    except ValueError as error:

        print(f"Estimation failed: {error}")
