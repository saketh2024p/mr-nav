
import numpy as np

from thesis.estimate_dynamics import estimate_dynamics


# True dynamics parameters
true_k = 0.75
true_ux = 1.0
true_uy = 0.0

actual = np.array([true_k, true_ux, true_uy])

# Experimental configuration
noise_std = 0.4
num_trials = 100
dt = 0.1

observation_counts = [
    2, 5, 10, 20, 50, 100, 200, 500
]

max_observations = max(observation_counts)

scenarios = {
    "Limited steering": np.pi / 36,
    "Full steering": np.pi
}

results = {
    name: {n: [] for n in observation_counts}
    for name in scenarios
}


for seed in range(num_trials):

    rng = np.random.default_rng(seed)

    # Generate a common base steering sequence
    base_actions = rng.uniform(
        -1, 1, max_observations
    )

    # Generate common Gaussian noise
    noise = rng.normal(
        0, noise_std, (max_observations, 2)
    )

    for name, angle_range in scenarios.items():

        actions = base_actions * angle_range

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

        for n in observation_counts:

            try:

                estimated = estimate_dynamics(
                    actions[:n],
                    velocities[:n]
                )

                errors = np.abs(
                    estimated - actual
                )

                results[name][n].append(errors)

            except ValueError:

                continue


# Summarize experimental results

for name, scenario_results in results.items():

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    for n, errors in scenario_results.items():

        print(f"\nObservations: {n}")
        print(f"Observation time: {n * dt:.1f} s")
        print(f"Valid trials: {len(errors)}/{num_trials}")

        if not errors:
            print("No valid estimates.")
            continue

        errors = np.asarray(errors)

        median_error = np.median(
            errors, axis=0
        )

        p90_error = np.percentile(
            errors, 90, axis=0
        )

        print(
            f"Median errors: "
            f"k={median_error[0]:.4f}, "
            f"ux={median_error[1]:.4f}, "
            f"uy={median_error[2]:.4f}"
        )

        print(
            f"90th percentile errors: "
            f"k={p90_error[0]:.4f}, "
            f"ux={p90_error[1]:.4f}, "
            f"uy={p90_error[2]:.4f}"
        )