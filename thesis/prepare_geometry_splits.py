
import csv
import hashlib
import os
import random

from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm


# ==========================================
# Configuration
# ==========================================

SEED = 42

SOURCE_DIR = Path(
    "dataset/vascular_env_2d_sim/"
    "unique_simulated_vessel_2d"
).resolve()

SPLIT_DIR = Path(
    "dataset/vascular_env_2d_sim/thesis_splits"
).resolve()

MANIFEST_PATH = Path(
    "thesis/geometry_split_manifest.csv"
)

TRAIN_RATIO = 0.70

VALIDATION_RATIO = 0.15


# ==========================================
# Protect existing data
# ==========================================

if not SOURCE_DIR.is_dir():

    raise FileNotFoundError(SOURCE_DIR)


if SPLIT_DIR.exists() or MANIFEST_PATH.exists():

    raise FileExistsError(
        "Geometry splits already exist. "
        "Do not overwrite the existing partition."
    )


# ==========================================
# Identify available geometry files
# ==========================================

files = sorted([

    path

    for path in SOURCE_DIR.iterdir()

    if path.is_file()
    and not path.name.startswith(".")

])


if not files:

    raise RuntimeError(
        "No geometry files found."
    )


print("\nStarting T08c geometry preparation")

print("Available files:", len(files))

print("Split seed:", SEED)


# ==========================================
# Validate and fingerprint geometries
# ==========================================

geometry_groups = defaultdict(list)


for path in tqdm(
    files,
    desc="Validating vascular geometries"
):

    image = torch.load(

        path,

        map_location="cpu",

        weights_only=True

    )


    if not isinstance(image, torch.Tensor):

        raise TypeError(
            f"Invalid tensor file: {path.name}"
        )


    if tuple(image.shape) != (3, 128, 128):

        raise ValueError(

            f"Unexpected geometry shape: "

            f"{path.name}, {image.shape}"

        )


    # Same safe-region definition as
    # the original vessel simulator

    occupancy_mask = (
        image[0] == 255
    )


    safe_pixels = int(
        occupancy_mask.sum().item()
    )


    if not 0 < safe_pixels <= 15000:

        raise ValueError(

            f"Invalid safe region: "

            f"{path.name}, {safe_pixels}"

        )


    # Generate fingerprint of navigable shape

    mask_bytes = (

        occupancy_mask

        .to(torch.uint8)

        .contiguous()

        .numpy()

        .tobytes()

    )


    fingerprint = hashlib.sha256(
        mask_bytes
    ).hexdigest()


    geometry_groups[fingerprint].append(
        path.name
    )


# ==========================================
# Split distinct geometry groups
# ==========================================

fingerprints = sorted(
    geometry_groups.keys()
)

rng = random.Random(SEED)

rng.shuffle(fingerprints)


num_groups = len(fingerprints)

num_train = int(
    num_groups * TRAIN_RATIO
)

num_validation = int(
    num_groups * VALIDATION_RATIO
)


splits = {

    "train": fingerprints[:num_train],

    "validation": fingerprints[
        num_train:
        num_train + num_validation
    ],

    "test": fingerprints[
        num_train + num_validation:
    ]

}


# ==========================================
# Validate split separation
# ==========================================

train_hashes = set(splits["train"])

validation_hashes = set(
    splits["validation"]
)

test_hashes = set(splits["test"])


assert train_hashes

assert validation_hashes

assert test_hashes


assert not (
    train_hashes & validation_hashes
)

assert not (
    train_hashes & test_hashes
)

assert not (
    validation_hashes & test_hashes
)


assert len(

    train_hashes

    | validation_hashes

    | test_hashes

) == num_groups


# ==========================================
# Create symbolic links
# ==========================================

manifest = []


for split, hashes in splits.items():

    destination = SPLIT_DIR / split

    destination.mkdir(
        parents=True,
        exist_ok=False
    )


    for fingerprint in hashes:

        for filename in geometry_groups[
            fingerprint
        ]:

            original_file = (
                SOURCE_DIR / filename
            )

            link_path = (
                destination / filename
            )


            relative_path = os.path.relpath(

                original_file,

                destination

            )


            link_path.symlink_to(
                relative_path
            )


            assert link_path.resolve() == (
                original_file.resolve()
            )


            manifest.append({

                "filename": filename,

                "geometry_hash": fingerprint,

                "split": split,

                "split_seed": SEED

            })


# ==========================================
# Verify all files are assigned exactly once
# ==========================================

assert len(manifest) == len(files)


assert len({

    row["filename"]

    for row in manifest

}) == len(files)


# ==========================================
# Save reproducible split manifest
# ==========================================

manifest.sort(
    key=lambda row: row["filename"]
)


with open(

    MANIFEST_PATH,

    "x",

    newline=""

) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=manifest[0].keys()

    )

    writer.writeheader()

    writer.writerows(manifest)


# ==========================================
# Final summary
# ==========================================

print("\n" + "=" * 65)

print("T08c GEOMETRY SPLIT SUMMARY")

print("=" * 65)

print("Total geometry files:", len(files))

print("Distinct geometry masks:", num_groups)

print(

    "Duplicate geometry files:",

    len(files) - num_groups

)


for split, hashes in splits.items():

    file_count = sum(

        len(geometry_groups[fingerprint])

        for fingerprint in hashes

    )


    print(f"\nSplit: {split}")

    print("Distinct geometries:", len(hashes))

    print("Total files:", file_count)

    print(

        f"Dataset percentage: "

        f"{file_count / len(files) * 100:.2f}%"

    )


print("\nTrain-validation overlap: 0")

print("Train-test overlap: 0")

print("Validation-test overlap: 0")

print("\nManifest saved to:", MANIFEST_PATH)

print("Split directories:", SPLIT_DIR)

print("\nT08c GEOMETRY SPLIT PASSED")