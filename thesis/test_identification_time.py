
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from thesis.estimate_dynamics import estimate_dynamics


# ==========================================
# Experimental configuration
# ==========================================

DT = 0.1

CHECK_INTERVAL = 5
REQUIRED_CONSECUTIVE_CHECKS = 3

ERROR_THRESHOLDS = np.array([
    0.10,  # Actuation strength
    0.10,  # Flow X
    0.10   # Flow Y
])

INPUT_PATH = Path(
    "thesis/results/T05_trajectories.csv"
)

OUTPUT_PATH = Path(
    "thesis/results/T06_identification_times.csv"
)


# ==========================================
# Load previously collected trajectories
# ==========================================

episodes = defaultdict(list)

with open(INPUT_PATH, newline="") as file:

    reader = csv.DictReader(file)

    for row in reader:

        episode = int(row["episode"])

        episodes[episode].append(row)


print("\nStarting T06 identification time analysis")
print("Episodes:", len(episodes))
print("Error thresholds:", ERROR_THRESHOLDS)

print(
    "Required consecutive checks:",
    REQUIRED_CONSECUTIVE_CHECKS
)

results = []


# ==========================================
# Evaluate each episode
# ==========================================

for episode, rows in sorted(episodes.items()):

    rows.sort(
        key=lambda row: int(row["step"])
    )

    actions = np.array([
        float(row["alpha"])
        for row in rows
    ])

    velocities = np.array([
        [
            float(row["vx"]),
            float(row["vy"])
        ]
        for row in rows
    ])

    actual = np.array([
        float(rows[0]["true_k"]),
        float(rows[0]["true_ux"]),
        float(rows[0]["true_uy"])
    ])

    consecutive_checks = 0

    first_hit_time = None
    confirmation_time = None

    final_estimate = None
    final_errors = None


    # Evaluate progressively longer histories

    for n in range(
        CHECK_INTERVAL,
        len(actions) + 1,
        CHECK_INTERVAL
    ):

        try:

            estimated = estimate_dynamics(
                actions[:n],
                velocities[:n]
            )

        except ValueError:

            consecutive_checks = 0
            continue

        errors = np.abs(
            estimated - actual
        )

        final_estimate = estimated
        final_errors = errors

        within_threshold = np.all(
            errors <= ERROR_THRESHOLDS
        )

        if within_threshold:

            if first_hit_time is None:

                first_hit_time = n * DT

            consecutive_checks += 1

        else:

            consecutive_checks = 0

        if (
            consecutive_checks
            >= REQUIRED_CONSECUTIVE_CHECKS
        ):

            confirmation_time = n * DT

            break


    # Record episode-level outcome

    confirmed = confirmation_time is not None

    result = {
        "episode": episode,
        "available_observations": len(actions),
        "available_observation_time": len(actions) * DT,
        "identified": int(confirmed),
        "first_hit_time": first_hit_time,
        "confirmation_time": confirmation_time,
        "estimated_k": "",
        "estimated_ux": "",
        "estimated_uy": "",
        "error_k": "",
        "error_ux": "",
        "error_uy": ""
    }

    if final_estimate is not None:

        result.update({
            "estimated_k": final_estimate[0],
            "estimated_ux": final_estimate[1],
            "estimated_uy": final_estimate[2],
            "error_k": final_errors[0],
            "error_ux": final_errors[1],
            "error_uy": final_errors[2]
        })

    results.append(result)

    if confirmed:

        print(
            f"Episode {episode:02d} | "
            f"First hit: {first_hit_time:.1f}s | "
            f"Confirmed: {confirmation_time:.1f}s"
        )

    else:

        print(
            f"Episode {episode:02d} | "
            f"Not confirmed | "
            f"Available time: {len(actions) * DT:.1f}s"
        )


# ==========================================
# Summary
# ==========================================

confirmed_results = [
    row for row in results
    if row["identified"] == 1
]

times = np.array([
    row["confirmation_time"]
    for row in confirmed_results
])

total_episodes = len(results)

print("\n" + "=" * 65)
print("T06 IDENTIFICATION TIME SUMMARY")
print("=" * 65)

print("Total episodes:", total_episodes)

print(
    "Confirmed episodes:",
    len(confirmed_results)
)

print(
    "Unconfirmed episodes:",
    total_episodes - len(confirmed_results)
)

print(
    f"Identification rate: "
    f"{len(confirmed_results) / total_episodes * 100:.2f}%"
)

if len(times) > 0:

    print(f"Minimum time: {np.min(times):.2f}s")
    print(f"Median time: {np.median(times):.2f}s")
    print(f"Mean time: {np.mean(times):.2f}s")
    print(f"Maximum time: {np.max(times):.2f}s")

    print(
        f"90th percentile time: "
        f"{np.percentile(times, 90):.2f}s"
    )


# ==========================================
# Identification rates at different deadlines
# ==========================================

print("\nIdentification rates by deadline")

deadlines = [1, 2, 5, 10, 20, 50]

for deadline in deadlines:

    count = sum(
        row["identified"] == 1
        and row["confirmation_time"] <= deadline
        for row in results
    )

    percentage = count / total_episodes * 100

    print(
        f"Within {deadline:2d}s: "
        f"{count}/{total_episodes} "
        f"({percentage:.2f}%)"
    )


# ==========================================
# Save results
# ==========================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_PATH, "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\nResults saved to:", OUTPUT_PATH)
