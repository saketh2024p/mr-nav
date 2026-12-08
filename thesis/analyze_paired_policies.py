
import csv
import math

from pathlib import Path


SOURCE = Path(
    "thesis/results/T10c_six_policy_evaluation/"
    "policy_evaluation.csv"
)

OUTPUT = Path(
    "thesis/results/T11a_paired_analysis"
)

POLICIES = (
    "nominal",
    "randomized",
    "classical",
    "gru",
    "oracle",
    "prior"
)

COMPARISONS = (
    ("randomized", "nominal"),
    ("classical", "randomized"),
    ("gru", "classical"),
    ("classical", "prior"),
    ("gru", "prior"),
    ("oracle", "prior"),
    ("oracle", "classical"),
)

SCENARIO_FIELDS = (
    "geometry",
    "start_x",
    "start_y",
    "target_x",
    "target_y",
    "true_k",
    "true_ux",
    "true_uy"
)

EXPECTED = {
    "nominal": (117, 121, 117, 119, 121, 123),
    "randomized": (109, 112, 112, 109, 115, 114),
}


def read_flag(value):

    value = str(value).strip().lower()

    if value in ("1", "1.0", "true"):
        return 1

    if value in ("0", "0.0", "false"):
        return 0

    raise ValueError(f"Unknown flag: {value}")


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    with SOURCE.open(newline="") as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 1536

    groups = {}

    # ======================================
    # Pair outcomes by scenario
    # ======================================

    for row in rows:

        condition = row["condition"]

        policy = row["policy"]

        assert condition in EXPECTED

        assert policy in POLICIES

        scenario = row["scenario"]

        group = groups.setdefault(

            (condition, scenario),

            {}

        )

        assert policy not in group

        row["success"] = read_flag(
            row["success"]
        )

        group[policy] = row

    assert len(groups) == 256

    comparisons = []

    strata = []

    for condition in EXPECTED:

        cases = [

            group

            for (c, _), group in groups.items()

            if c == condition

        ]

        assert len(cases) == 128

        # Verify identical scenario assignments

        for group in cases:

            assert set(group) == set(POLICIES)

            reference = group["prior"]

            for row in group.values():

                assert all(

                    row[field] == reference[field]

                    for field in SCENARIO_FIELDS

                )

        counts = tuple(

            sum(
                group[policy]["success"]
                for group in cases
            )

            for policy in POLICIES

        )

        assert counts == EXPECTED[condition]

        print(
            f"\n{condition.upper()} "
            "— paired success counts"
        )

        # ==================================
        # Paired policy comparisons
        # ==================================

        for a, b in COMPARISONS:

            wins = sum(

                group[a]["success"] == 1

                and group[b]["success"] == 0

                for group in cases

            )

            losses = sum(

                group[a]["success"] == 0

                and group[b]["success"] == 1

                for group in cases

            )

            both = sum(

                group[a]["success"]

                == group[b]["success"]

                == 1

                for group in cases

            )

            neither = (

                len(cases)

                - wins

                - losses

                - both

            )

            discordant = wins + losses

            # Exact two-sided McNemar test

            p = min(

                1.0,

                2 * sum(

                    math.comb(discordant, i)

                    for i in range(
                        min(wins, losses) + 1
                    )

                ) / 2**discordant

            )

            delta = (

                100 * (wins - losses)

                / len(cases)

            )

            assert wins + both == sum(

                group[a]["success"]

                for group in cases

            )

            assert losses + both == sum(

                group[b]["success"]

                for group in cases

            )

            comparisons.append(dict(

                condition=condition,

                policy=a,

                reference=b,

                n=len(cases),

                wins=wins,

                losses=losses,

                both_success=both,

                neither_success=neither,

                difference_pp=delta,

                exact_mcnemar_p=p

            ))

            print(

                f"{a:10s} vs {b:10s}: "

                f"wins={wins:2d}, "

                f"losses={losses:2d}, "

                f"both={both:3d}, "

                f"neither={neither:2d}, "

                f"delta={delta:+.2f} pp, "

                f"p={p:.4f}"

            )

        # ==================================
        # Control-authority analysis
        # ==================================

        if condition == "randomized":

            bins = {

                "margin_le_0.5": [],

                "margin_0.5_to_1": [],

                "margin_gt_1": []

            }

            for group in cases:

                reference = group["prior"]

                k = float(reference["true_k"])

                ux = float(reference["true_ux"])

                uy = float(reference["true_uy"])

                margin = (

                    2 * k - math.hypot(ux, uy)

                )

                assert math.isfinite(margin)

                if margin <= 0.5:

                    label = "margin_le_0.5"

                elif margin <= 1:

                    label = "margin_0.5_to_1"

                else:

                    label = "margin_gt_1"

                bins[label].append(group)

            assert sum(

                map(len, bins.values())

            ) == len(cases)

            print(

                "\nRANDOMIZED — exploratory "

                "control-authority strata"

            )

            for label, subset in bins.items():

                print(

                    f"{label}: n={len(subset)}"

                )

                for policy in POLICIES:

                    successes = sum(

                        group[policy]["success"]

                        for group in subset

                    )

                    rate = (

                        100 * successes / len(subset)

                        if subset

                        else None

                    )

                    strata.append(dict(

                        stratum=label,

                        policy=policy,

                        n=len(subset),

                        successes=successes,

                        success_pct=rate

                    ))

                    rate_text = (

                        f" ({rate:.2f}%)"

                        if rate is not None

                        else " (NA)"

                    )

                    print(

                        f"  {policy:10s}: "

                        f"{successes}/{len(subset)}"

                        + rate_text

                    )

    # ======================================
    # Save results
    # ======================================

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    for filename, data in [

        ("paired_comparisons.csv", comparisons),

        ("authority_strata.csv", strata)

    ]:

        with (OUTPUT / filename).open(

            "x",

            newline=""

        ) as file:

            writer = csv.DictWriter(

                file,

                fieldnames=list(data[0])

            )

            writer.writeheader()

            writer.writerows(data)

    print("\nT11a PAIRED ANALYSIS SUMMARY")

    print("Condition-specific scenarios:", len(groups))

    print("Paired comparisons:", len(comparisons))

    print("Authority stratum records:", len(strata))

    print("Output:", OUTPUT)

    print("\nT11a PAIRED ANALYSIS PASSED")


if __name__ == "__main__":

    main()
