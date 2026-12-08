
import numpy as np

from thesis.estimate_dynamics import estimate_dynamics


rng = np.random.default_rng(42)

# True dynamics parameters
true_k = 0.75
true_ux = 1.0
true_uy = 0.0

# Experimental configuration
num_observations = 100
noise_std = 0.4

# Generate steering actions
actions = rng.uniform(
    -np.pi,
    np.pi,
    num_observations
)

# Generate velocities with Gaussian noise
vx = (
    2 * true_k * np.sin(actions)
    + true_ux
    + rng.normal(0, noise_std, num_observations)
)

vy = (
    2 * true_k * np.cos(actions)
    + true_uy
    + rng.normal(0, noise_std, num_observations)
)

velocities = np.column_stack((vx, vy))

# Estimate unknown parameters
estimated = estimate_dynamics(actions, velocities)

actual = np.array([true_k, true_ux, true_uy])

errors = np.abs(estimated - actual)

# Display results
names = ["Actuation strength", "Flow X", "Flow Y"]

for i, name in enumerate(names):
    print(f"\n{name}")
    print(f"Actual:    {actual[i]:.4f}")
    print(f"Estimated: {estimated[i]:.4f}")
    print(f"Error:     {errors[i]:.4f}")
