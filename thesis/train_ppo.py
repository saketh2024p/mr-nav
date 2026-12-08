
import argparse
import hashlib
import json
import platform
import random
import time

from pathlib import Path

import numpy as np
import torch

from cfg.vessel_env_cfg import (
    VesselEnvCfg,
    VesselEnvActorCriticCfg,
)

from cfg.alg_cfg import PPOCfg, RunnerCfg

from thesis.adaptive_vessel_env import AdaptiveVesselEnv
from thesis.gru_adaptive_vessel_env import GRUAdaptiveVesselEnv
from thesis.dynamics_control_env import (
    OracleVesselEnv,
    ConstantPriorVesselEnv,
)

from thesis.split_vessel_env import (
    SplitVesselEnv,
    MANIFEST_PATH
)

from thesis.normalized_runner import (
    NormalizedOnPolicyRunner
)


# ==========================================
# Command-line arguments
# ==========================================

def build_parser():

    parser = argparse.ArgumentParser(
        description="Controlled PPO training"
    )

    parser.add_argument(
        "--mode",
        choices=["nominal", "randomized", "classical", "gru", "oracle", "prior"],
        required=True
    )

    parser.add_argument(
        "--num-envs",
        type=int,
        default=16
    )

    parser.add_argument(
        "--steps-per-env",
        type=int,
        default=48
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=3
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--geometry-seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--save-interval",
        type=int,
        default=50
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="thesis/results/ppo_training"
    )

    parser.add_argument(
        "--gru-checkpoint",
        type=Path,
        default=Path(
            "thesis/results/T09d_gru_training/best_gru.pt"
        )
    )

    return parser


# ==========================================
# Reproducibility
# ==========================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ==========================================
# Model fingerprint
# ==========================================

def model_fingerprint(model):

    digest = hashlib.sha256()

    for name, value in sorted(
        model.state_dict().items()
    ):

        digest.update(name.encode())

        digest.update(

            value.detach()

            .cpu()

            .contiguous()

            .numpy()

            .tobytes()

        )

    return digest.hexdigest()


# ==========================================
# Save JSON metadata
# ==========================================

def save_json(path, data):

    with open(path, "x") as file:

        json.dump(
            data,
            file,
            indent=4
        )


# ==========================================
# Main training function
# ==========================================

def train(args):

    for value in [

        args.num_envs,

        args.steps_per_env,

        args.iterations,

        args.save_interval,

        args.threads

    ]:

        if value <= 0:

            raise ValueError(
                "Training configuration must be positive."
            )


    set_seed(args.seed)

    torch.set_num_threads(args.threads)


    # ======================================
    # Initialize training environment
    # ======================================

    env_cfg = VesselEnvCfg()

    env_cfg.num_envs = args.num_envs

    randomize = (
        args.mode in ("randomized", "classical", "gru", "oracle", "prior")
    )

    env = SplitVesselEnv(

        env_cfg,

        split="train",

        geometry_seed=args.geometry_seed,

        randomize=randomize,

        k_range=(0.5, 1.5),

        flow_x_range=(-1.0, 1.0),

        flow_y_range=(-1.0, 1.0)

    )


    # ======================================
    # Initialize PPO configuration
    # ======================================

    gru_checkpoint_hash = None
    gru_state_hash = None

    if args.mode == "oracle":
        env = OracleVesselEnv(env)

    elif args.mode == "prior":
        env = ConstantPriorVesselEnv(env)

    elif args.mode == "classical":
        env = AdaptiveVesselEnv(env)

    elif args.mode == "gru":

        if not args.gru_checkpoint.is_file():
            raise FileNotFoundError(args.gru_checkpoint)

        gru_checkpoint_hash = hashlib.sha256(
            args.gru_checkpoint.read_bytes()
        ).hexdigest()

        env = GRUAdaptiveVesselEnv(
            env,
            checkpoint_path=args.gru_checkpoint
        )

        assert not env.estimator.model.training

        assert not any(
            p.requires_grad
            for p in env.estimator.model.parameters()
        )

        gru_state_hash = model_fingerprint(
            env.estimator.model
        )

    actor_critic_cfg = (
        VesselEnvActorCriticCfg()
    )

    ppo_cfg = PPOCfg()

    runner_cfg = RunnerCfg()

    runner_cfg.batch_size = (

        args.num_envs

        * args.steps_per_env

    )

    runner_cfg.save_interval = (
        args.save_interval
    )

    runner_cfg.log_dir = str(

        Path(args.output_dir)

        / args.mode

        / f"seed_{args.seed}"

    )


    assert (

        runner_cfg.batch_size

        % ppo_cfg.num_mini_batches == 0

    )


    # Reset random seeds before creating
    # the actor and critic networks

    set_seed(args.seed)


    runner = NormalizedOnPolicyRunner(

        env,

        actor_critic_cfg,

        ppo_cfg,

        runner_cfg,

        visualize=False

    )


    expected_obs = 80 if args.mode in ("classical", "gru", "oracle", "prior") else 77

    assert env.num_obs == expected_obs
    assert env.num_actor_input == expected_obs
    assert env.num_critic_input == expected_obs

    assert (

        runner.num_steps_per_env

        == args.steps_per_env

    )


    # ======================================
    # Record initial model fingerprint
    # ======================================

    initial_hash = model_fingerprint(

        runner.alg.actor_critic

    )


    # ======================================
    # Create unique training directory
    # ======================================

    run_dir = Path(runner.log_dir)

    run_dir.mkdir(

        parents=True,

        exist_ok=False

    )


    # ======================================
    # Save experimental configuration
    # ======================================

    expected_transitions = (

        runner_cfg.batch_size

        * args.iterations

    )

    manifest_hash = hashlib.sha256(

        MANIFEST_PATH.read_bytes()

    ).hexdigest()


    configuration = {

        "mode": args.mode,

        "seed": args.seed,

        "geometry_seed": args.geometry_seed,

        "dataset_split": "train",

        "num_envs": args.num_envs,

        "steps_per_env": args.steps_per_env,

        "batch_size": runner_cfg.batch_size,

        "iterations": args.iterations,

        "expected_transitions": (
            expected_transitions
        ),

        "save_interval": args.save_interval,

        "cpu_threads": args.threads,

        "observation_size": env.num_obs,

        "gru_checkpoint": (
            str(args.gru_checkpoint)
            if args.mode == "gru"
            else None
        ),

        "gru_checkpoint_hash": gru_checkpoint_hash,

        "gru_state_hash": gru_state_hash,

        "observation_source": (
            "classical_prior_regularized_ls"
            if args.mode == "classical"
            else "gru_frozen_recurrent"
            if args.mode == "gru"
            else "oracle_ground_truth"
            if args.mode == "oracle"
            else "constant_prior"
            if args.mode == "prior"
            else "navigation_only"
        ),

        "estimator": (
            {
                "prior": [1.0, 0.0, 0.0],
                "precision_diagonal": [1.92, 0.48, 0.48],
                "lower_bounds": [0.5, -1.0, -1.0],
                "upper_bounds": [1.5, 1.0, 1.0],
                "dtype": "float64"
            }
            if args.mode == "classical"
            else None
        ),

        "actor_hidden_dims": (
            actor_critic_cfg.actor_hidden_dims
        ),

        "critic_hidden_dims": (
            actor_critic_cfg.critic_hidden_dims
        ),

        "learning_rate": ppo_cfg.learning_rate,

        "learning_epochs": (
            ppo_cfg.num_learning_epochs
        ),

        "mini_batches": (
            ppo_cfg.num_mini_batches
        ),

        "gamma": ppo_cfg.gamma,

        "gae_lambda": ppo_cfg.gae_lambda,

        "clip_param": ppo_cfg.clip_param,

        "entropy_coef": ppo_cfg.entropy_coef,

        "noise_level": env_cfg.noise_level,

        "dt": env.dt,

        "max_episode_length": (
            env.max_episode_length
        ),

        "randomized_dynamics": randomize,

        "k_range": (

            [0.5, 1.5]

            if randomize

            else [1.0, 1.0]

        ),

        "flow_x_range": (

            [-1.0, 1.0]

            if randomize

            else [0.0, 0.0]

        ),

        "flow_y_range": (

            [-1.0, 1.0]

            if randomize

            else [0.0, 0.0]

        ),

        "initial_model_hash": initial_hash,

        "geometry_manifest_hash": manifest_hash,

        "device": str(env.device),

        "python_version": platform.python_version(),

        "torch_version": str(torch.__version__),

        "pretrained_weights": False

    }


    save_json(

        run_dir / "training_config.json",

        configuration

    )


    save_json(

        run_dir / "training_geometries.json",

        {

            "geometry_seed": args.geometry_seed,

            "geometry_names": env.geometry_names

        }

    )


    # ======================================
    # Display training details
    # ======================================

    print("\nStarting controlled PPO training")

    print("Mode:", args.mode)

    print("Device:", env.device)

    print("Training seed:", args.seed)

    print("Geometry seed:", args.geometry_seed)

    print("Environments:", args.num_envs)

    print("Batch size:", runner_cfg.batch_size)

    print("Iterations:", args.iterations)

    print("Expected transitions:", expected_transitions)

    print("Initial model hash:", initial_hash)

    print("Geometry manifest hash:", manifest_hash)

    print("\nFirst five dynamics assignments:")

    print(env.get_dynamics_parameters()[:5])

    print("\nTraining directory:", run_dir)


    # ======================================
    # Execute training
    # ======================================

    start_time = time.perf_counter()

    try:

        runner.learn(args.iterations)

    finally:

        if runner.writer is not None:

            runner.writer.close()


    runtime = (

        time.perf_counter()

        - start_time

    )


    # ======================================
    # Validate final model
    # ======================================

    final_hash = model_fingerprint(

        runner.alg.actor_critic

    )

    weights_changed = (

        initial_hash != final_hash

    )

    finite_parameters = all(

        torch.isfinite(parameter).all().item()

        for parameter

        in runner.alg.actor_critic.parameters()

    )


    checkpoint_path = (

        run_dir

        / f"model_{runner.current_learning_iteration}.pt"

    )


    assert checkpoint_path.exists()


    checkpoint = torch.load(

        checkpoint_path,

        map_location="cpu",

        weights_only=True

    )


    checkpoint_matches = all(

        torch.equal(

            value.detach().cpu(),

            checkpoint["model_state_dict"][name]

        )

        for name, value

        in runner.alg.actor_critic.state_dict().items()

    )


    normalizer_saved = (

        "obs_norm_state_dict" in checkpoint

    )


    assert (

        runner.tot_timesteps

        == expected_transitions

    )

    assert weights_changed

    assert finite_parameters

    assert checkpoint_matches

    assert normalizer_saved

    if args.mode == "gru":

        assert model_fingerprint(
            env.estimator.model
        ) == gru_state_hash

        assert hashlib.sha256(
            args.gru_checkpoint.read_bytes()
        ).hexdigest() == gru_checkpoint_hash

        assert not env.estimator.model.training

        assert not any(
            p.requires_grad
            for p in env.estimator.model.parameters()
        )

        print("Frozen GRU verification: PASSED")
        print("GRU checkpoint hash:", gru_checkpoint_hash)
        print("GRU model state hash:", gru_state_hash)

    assert runner.obs_normalizer.mean.shape == (expected_obs,)

    assert checkpoint["obs_norm_state_dict"]["count"].item() == (
        runner.obs_normalizer.count.item()
    )


    # ======================================
    # Save final training summary
    # ======================================

    summary = {

        "mode": args.mode,

        "expected_transitions": (
            expected_transitions
        ),

        "actual_transitions": (
            runner.tot_timesteps
        ),

        "runtime_seconds": runtime,

        "transitions_per_second": (

            runner.tot_timesteps / runtime

        ),

        "weights_changed": weights_changed,

        "finite_parameters": finite_parameters,

        "checkpoint_matches": checkpoint_matches,

        "normalizer_saved": normalizer_saved,

        "normalizer_count": (

            runner.obs_normalizer.count.item()

        ),

        "initial_model_hash": initial_hash,

        "final_model_hash": final_hash,

        "checkpoint": str(checkpoint_path)

    }


    save_json(

        run_dir / "training_summary.json",

        summary

    )


    print("\n" + "=" * 65)

    print("CONTROLLED PPO TRAINING SUMMARY")

    print("=" * 65)

    for key, value in summary.items():

        print(f"{key}: {value}")


    print("\nCONTROLLED PPO TRAINING PASSED")


# ==========================================
# Entry point
# ==========================================

if __name__ == "__main__":

    parser = build_parser()

    arguments = parser.parse_args()

    train(arguments)
