
import csv
import random
from pathlib import Path

import torch
from tqdm import tqdm

from cfg.vessel_env_cfg import VesselEnvCfg

from thesis.domain_randomized_env import (
    DomainRandomizedVesselEnv
)


# ==========================================
# Dataset configuration
# ==========================================

SOURCE_DIR = Path(
    "dataset/vascular_env_2d_sim/"
    "unique_simulated_vessel_2d"
)

SPLIT_DIR = Path(
    "dataset/vascular_env_2d_sim/thesis_splits"
)

MANIFEST_PATH = Path(
    "thesis/geometry_split_manifest.csv"
)


# ==========================================
# Split-aware vessel environment
# ==========================================

class SplitVesselEnv(DomainRandomizedVesselEnv):

    def __init__(
        self,
        env_cfg,
        split="train",
        geometry_seed=42,
        **kwargs
    ):

        if split not in (
            "train",
            "validation",
            "test"
        ):

            raise ValueError(
                f"Invalid dataset split: {split}"
            )

        self.split = split

        self.geometry_seed = geometry_seed

        self.geometry_names = []

        self.geometry_directory = (
            SPLIT_DIR / split
        )


        # Verify dataset against manifest

        with open(
            MANIFEST_PATH,
            newline=""
        ) as file:

            manifest = list(
                csv.DictReader(file)
            )


        expected_files = {

            row["filename"]

            for row in manifest

            if row["split"] == split

        }


        actual_files = {

            path.name

            for path

            in self.geometry_directory.iterdir()

        }


        if actual_files != expected_files:

            raise ValueError(
                f"Dataset manifest mismatch: {split}"
            )


        for filename in actual_files:

            split_file = (
                self.geometry_directory / filename
            )

            original_file = (
                SOURCE_DIR / filename
            )

            if (
                not split_file.is_file()
                or split_file.resolve()
                != original_file.resolve()
            ):

                raise ValueError(
                    f"Invalid geometry link: {filename}"
                )


        # Create independent simulation config

        env_cfg.sim = VesselEnvCfg.sim()

        env_cfg.sim.sim_vessel2d_dataset_path = str(
            self.geometry_directory
        )


        # Initialize existing environment

        super().__init__(
            env_cfg,
            **kwargs
        )


    # ======================================
    # Reproducible geometry loading
    # ======================================

    def _create_sim(self):

        image_files = sorted(

            path.name

            for path

            in self.geometry_directory.iterdir()

            if path.is_file()

        )


        num_available_imgs = len(
            image_files
        )

        if num_available_imgs == 0:

            raise RuntimeError(
                "No geometries available."
            )


        num_selected_imgs = min(

            self.num_envs,

            num_available_imgs

        )


        # Preserve original simulation buffers

        self.safe_regions = torch.zeros(

            (self.num_envs, 15000, 2),

            dtype=torch.long,

            device=self.device

        )


        self.binary_imgs_tensor = torch.zeros(

            (
                self.num_envs,
                self.sim_height,
                self.sim_width
            ),

            dtype=torch.uint8,

            device=self.device

        )


        self.rgb_imgs_tensor = torch.zeros(

            (
                self.num_envs,
                3,
                self.sim_width,
                self.sim_height
            ),

            dtype=torch.uint8,

            device=self.device

        )


        # Independent geometry random generator

        geometry_rng = random.Random(
            self.geometry_seed
        )


        selected_files = geometry_rng.sample(

            image_files,

            num_selected_imgs

        )


        # Load selected geometries

        for img_id, filename in tqdm(

            enumerate(selected_files),

            total=num_selected_imgs,

            desc=f"Loading {self.split} geometries"

        ):

            image_path = (
                self.geometry_directory
                / filename
            )


            image = torch.load(

                image_path,

                map_location="cpu",

                weights_only=True

            ).to(self.device)


            expected_shape = (

                3,

                self.sim_width,

                self.sim_height

            )


            if tuple(image.shape) != expected_shape:

                raise ValueError(
                    f"Invalid geometry: {filename}"
                )


            self.rgb_imgs_tensor[img_id] = image


            safe_region = torch.nonzero(

                image[0] == 255

            )


            if not 0 < len(safe_region) <= 15000:

                raise ValueError(
                    f"Invalid safe region: {filename}"
                )


            self.safe_regions[

                img_id,

                :safe_region.shape[0],

                :

            ] = safe_region


            self.geometry_names.append(
                filename
            )


        # Preserve original geometry reuse behavior

        for img_id in range(

            num_selected_imgs,

            self.num_envs

        ):

            reuse_id = (
                img_id % num_selected_imgs
            )


            self.rgb_imgs_tensor[img_id] = (

                self.rgb_imgs_tensor[reuse_id]

            )


            self.safe_regions[img_id] = (

                self.safe_regions[reuse_id]

            )


            self.geometry_names.append(

                self.geometry_names[reuse_id]

            )


        assert len(
            self.geometry_names
        ) == self.num_envs