
import csv
import random

import numpy as np
import torch

from cfg.vessel_env_cfg import VesselEnvCfg

from thesis.split_vessel_env import (
    SplitVesselEnv,
    SOURCE_DIR,
    MANIFEST_PATH
)


# ==========================================
# Configuration
# ==========================================

NUM_ENVS = 4

GEOMETRY_SEED = 42

random.seed(42)

np.random.seed(42)

torch.manual_seed(42)


# ==========================================
# Load geometry manifest
# ==========================================

with open(
    MANIFEST_PATH,
    newline=""
) as file:

    manifest = list(
        csv.DictReader(file)
    )


allowed_geometries = {

    split: {

        row["filename"]

        for row in manifest

        if row["split"] == split

    }

    for split in (
        "train",
        "validation",
        "test"
    )

}


# ==========================================
# Environment creation helper
# ==========================================

def create_environment(
    split,
    geometry_seed,
    randomize=True
):

    env_cfg = VesselEnvCfg()

    env_cfg.num_envs = NUM_ENVS

    return SplitVesselEnv(

        env_cfg,

        split=split,

        geometry_seed=geometry_seed,

        randomize=randomize

    )


# ==========================================
# Test 1: Dataset split integration
# ==========================================

print("\nT08c Geometry Integration Validation")

selected_geometries = {}


for split in (
    "train",
    "validation",
    "test"
):

    env = create_environment(

        split,

        GEOMETRY_SEED

    )


    selected_geometries[split] = list(

        env.geometry_names

    )


    assert len(

        env.geometry_names

    ) == NUM_ENVS


    assert set(

        env.geometry_names

    ).issubset(

        allowed_geometries[split]

    )


    obs = env.get_observations()


    assert obs.shape == (

        NUM_ENVS, 77

    )

    assert torch.isfinite(obs).all()


    # Verify actual loaded geometry tensors

    for index, filename in enumerate(
        env.geometry_names
    ):

        original_image = torch.load(

            SOURCE_DIR / filename,

            map_location="cpu",

            weights_only=True

        ).to(torch.uint8)


        loaded_image = (

            env.rgb_imgs_tensor[index]

            .cpu()

        )


        assert torch.equal(

            original_image,

            loaded_image

        )


    print(f"\nSplit: {split}")

    print(

        "Available geometries:",

        len(allowed_geometries[split])

    )

    print(

        "Selected geometries:",

        len(env.geometry_names)

    )

    print("Observation shape:", obs.shape)


    for filename in env.geometry_names:

        print("  ", filename)


    print(f"{split} integration PASSED")

    del env


print("\nTest 1 PASSED: Correct dataset loading")


# ==========================================
# Test 2: Cross-partition separation
# ==========================================

train_names = set(
    selected_geometries["train"]
)

validation_names = set(
    selected_geometries["validation"]
)

test_names = set(
    selected_geometries["test"]
)


assert not (
    train_names & validation_names
)

assert not (
    train_names & test_names
)

assert not (
    validation_names & test_names
)


print("Test 2 PASSED: No geometry overlap")


# ==========================================
# Test 3: Reproducible geometry selection
# ==========================================

# Change unrelated random seeds

random.seed(999)

np.random.seed(999)

torch.manual_seed(999)


repeated_env = create_environment(

    "train",

    GEOMETRY_SEED,

    randomize=False

)


assert repeated_env.geometry_names == (

    selected_geometries["train"]

)


print(

    "Test 3 PASSED: Reproducible geometry selection"

)


del repeated_env


# ==========================================
# Test 4: Different geometry seed
# ==========================================

different_env = create_environment(

    "train",

    GEOMETRY_SEED + 1

)


assert different_env.geometry_names != (

    selected_geometries["train"]

)


print(

    "Test 4 PASSED: Different seed selects "
    "different geometries"

)


del different_env


# ==========================================
# Final summary
# ==========================================

print("\n" + "=" * 65)

print("T08c GEOMETRY INTEGRATION SUMMARY")

print("=" * 65)

print("Training geometries:", len(allowed_geometries["train"]))

print("Validation geometries:", len(allowed_geometries["validation"]))

print("Testing geometries:", len(allowed_geometries["test"]))

print("Geometry seed:", GEOMETRY_SEED)

print("Dataset isolation: PASSED")

print("Tensor verification: PASSED")

print("Reproducibility: PASSED")

print("\nT08c GEOMETRY INTEGRATION PASSED")
