
import argparse
import csv
import hashlib
import json
import random

from pathlib import Path

import numpy as np
import torch

from cfg.vessel_env_cfg import (
    VesselEnvCfg,
    VesselEnvActorCriticCfg,
)

from cfg.alg_cfg import PPOCfg, RunnerCfg

from alg.on_policy_runner import OnPolicyRunner

from thesis.adaptive_vessel_env import AdaptiveVesselEnv

from thesis.split_vessel_env import (
    SplitVesselEnv,
    MANIFEST_PATH,
)


# ==========================================
# Configuration
# ==========================================

EVALUATION_SEED = 2028
GEOMETRY_SEED = 2028
PARAMETER_SEED = 2029
NOISE_SEED = 3000

ROOT = Path("thesis/results")

DEFAULT_NOMINAL = (
    ROOT / "ppo_training/nominal/seed_42/"
    "SplitVesselEnv/20261207_768_16_0/model_2.pt"
)

DEFAULT_RANDOMIZED = (
    ROOT / "ppo_training/randomized/seed_42/"
    "SplitVesselEnv/20261207_768_16_0/model_2.pt"
)


# ==========================================
# Command-line arguments
# ==========================================

def build_parser():

    parser = argparse.ArgumentParser(
        description="Paired PPO validation evaluation"
    )

    parser.add_argument(
        "--nominal-checkpoint",
        type=Path,
        default=DEFAULT_NOMINAL
    )

    parser.add_argument(
        "--randomized-checkpoint",
        type=Path,
        default=DEFAULT_RANDOMIZED
    )

    parser.add_argument(
        "--num-envs",
        type=int,
        default=16
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "T09c_evaluation"
    )

    parser.add_argument(
        "--classical-checkpoint",
        type=Path,
        required=True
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
# Verify training configurations
# ==========================================

def verify_training_runs(checkpoints):

    configs = {}
    geometries = {}

    manifest_hash = hashlib.sha256(
        MANIFEST_PATH.read_bytes()
    ).hexdigest()

    for mode, checkpoint in checkpoints.items():

        if not checkpoint.is_file():

            raise FileNotFoundError(checkpoint)

        run_dir = checkpoint.parent

        configs[mode] = json.loads(
            (
                run_dir / "training_config.json"
            ).read_text()
        )

        geometries[mode] = json.loads(
            (
                run_dir / "training_geometries.json"
            ).read_text()
        )["geometry_names"]

        assert configs[mode]["mode"] == mode

        assert configs[mode]["dataset_split"] == "train"

        assert (
            configs[mode]["geometry_manifest_hash"]
            == manifest_hash
        )

    nominal = configs["nominal"]
    randomized = configs["randomized"]

    assert (
        nominal["initial_model_hash"]
        == randomized["initial_model_hash"]
    )

    assert (
        geometries["nominal"]
        == geometries["randomized"]
    )

    assert (
        nominal["expected_transitions"]
        == randomized["expected_transitions"]
    )

    classical = configs["classical"]

    assert geometries["classical"] == geometries["randomized"]

    matched_fields = [
        "seed",
        "geometry_seed",
        "num_envs",
        "steps_per_env",
        "batch_size",
        "iterations",
        "expected_transitions",
        "learning_rate",
        "learning_epochs",
        "mini_batches",
        "gamma",
        "gae_lambda",
        "clip_param",
        "entropy_coef",
        "noise_level",
        "dt",
        "max_episode_length"
    ]

    for field in matched_fields:
        assert (
            nominal[field]
            == randomized[field]
            == classical[field]
        ), f"Training configuration mismatch: {field}"

    assert nominal["observation_size"] == 77
    assert randomized["observation_size"] == 77
    assert classical["observation_size"] == 80

    assert not nominal["randomized_dynamics"]
    assert randomized["randomized_dynamics"]
    assert classical["randomized_dynamics"]

    assert classical["observation_source"] == (
        "classical_prior_regularized_ls"
    )

    for mode, checkpoint in checkpoints.items():
        expected_name = (
            f'model_{configs[mode]["iterations"] - 1}.pt'
        )
        assert checkpoint.name == expected_name

    print("Classical training configuration matched: True")
    print("Observation dimensions verified: 77, 77, 80")
    print("Baseline initialization matched: True")
    print("Training geometries matched: True")
    print("Training budgets matched: True")
    print("Geometry manifest verified: True")


# ==========================================
# Generate evaluation dynamics
# ==========================================

def generate_parameters(condition, num_envs):

    if condition == "nominal":

        return np.tile(
            [1.0, 0.0, 0.0],
            (num_envs, 1)
        ).astype(np.float32)

    rng = np.random.default_rng(
        PARAMETER_SEED
    )

    parameters = np.column_stack((

        rng.uniform(0.5, 1.5, num_envs),

        rng.uniform(-1.0, 1.0, num_envs),

        rng.uniform(-1.0, 1.0, num_envs)

    ))

    return parameters.astype(np.float32)


# ==========================================
# Evaluate one policy under one condition
# ==========================================

def evaluate(
    mode,
    condition,
    checkpoint,
    num_envs,
    output_dir
):

    set_seed(EVALUATION_SEED)

    env_cfg = VesselEnvCfg()
    env_cfg.num_envs = num_envs

    # Use only held-out validation geometries

    env = SplitVesselEnv(

        env_cfg,

        split="validation",

        geometry_seed=GEOMETRY_SEED,

        randomize=False

    )

    parameters = generate_parameters(
        condition,
        num_envs
    )

    parameter_tensor = torch.tensor(

        parameters,

        device=env.device

    )

    # Assign fixed dynamics for first episodes

    env.actuation_multiplier.copy_(
        parameter_tensor[:, 0]
    )

    env.flow_x.copy_(
        parameter_tensor[:, 1]
    )

    env.flow_y.copy_(
        parameter_tensor[:, 2]
    )

    env.actions.zero_()
    env.compute_observation()

    initial_positions = (
        env.pos.detach().cpu().numpy().copy()
    )

    initial_targets = (
        env.targets.detach().cpu().numpy().copy()
    )

    geometry_names = list(
        env.geometry_names
    )

    scenario_signature = {

        "geometries": geometry_names,

        "positions": initial_positions,

        "targets": initial_targets,

        "parameters": parameters.copy()

    }


    # ======================================
    # Load trained PPO checkpoint
    # ======================================

    if mode == "classical":
        env = AdaptiveVesselEnv(env)

    expected_obs = 80 if mode == "classical" else 77

    assert env.num_obs == expected_obs

    runner_cfg = RunnerCfg()

    runner_cfg.batch_size = num_envs * 48

    runner_cfg.log_dir = str(
        output_dir / "_runner"
    )

    runner = OnPolicyRunner(

        env,

        VesselEnvActorCriticCfg(),

        PPOCfg(),

        runner_cfg,

        visualize=False

    )

    runner.load(
        str(checkpoint),
        load_optimizer=False
    )

    runner.alg.actor_critic.eval()
    runner.obs_normalizer.eval()

    normalizer_count_before = (
        runner.obs_normalizer.count.item()
    )


    # ======================================
    # Initialize evaluation buffers
    # ======================================

    finished = torch.zeros(

        num_envs,

        dtype=torch.bool,

        device=env.device

    )

    episode_rewards = torch.zeros(

        num_envs,

        device=env.device

    )

    results = []

    obs = env.get_observations()

    max_steps = env.max_episode_length + 1

    assert torch.all(
        env.step_counter == 0
    )

    print(
        f"\nPolicy: {mode} | "
        f"Condition: {condition}"
    )


    # ======================================
    # Execute first episode per environment
    # ======================================

    with torch.inference_mode():

        for step in range(1, max_steps + 1):

            active = ~finished

            normalized_obs = (
                runner.obs_normalizer(obs)
            )

            # Deterministic mean-action inference

            actions = (
                runner.alg.actor_critic
                .act_inference(normalized_obs)
            )

            assert torch.isfinite(actions).all()

            # Match disturbance sequence across
            # policies at each step and env index

            torch.manual_seed(
                NOISE_SEED + step
            )

            obs, rewards, dones, extras = (
                env.step(actions)
            )

            episode_rewards[active] += (
                rewards.reshape(-1)[active]
            )

            done_mask = (
                dones.bool().reshape(-1)
            )

            newly_finished = (
                active & done_mask
            )

            finished_ids = (

                newly_finished

                .nonzero(as_tuple=False)

                .flatten()

                .tolist()

            )

            for index in finished_ids:

                success = bool(
                    env.targets_reached[index].item()
                )

                collision = not bool(
                    env.in_vessel[index].item()
                )

                out_of_bounds = bool(
                    env.out_of_bound_buffer[index].item()
                )

                timeout = step > env.max_episode_length

                assert (
                    success
                    or collision
                    or out_of_bounds
                    or timeout
                )

                results.append({

                    "policy": mode,

                    "condition": condition,

                    "scenario": index,

                    "geometry": geometry_names[index],

                    "start_x": float(
                        initial_positions[index, 0]
                    ),

                    "start_y": float(
                        initial_positions[index, 1]
                    ),

                    "target_x": float(
                        initial_targets[index, 0]
                    ),

                    "target_y": float(
                        initial_targets[index, 1]
                    ),

                    "true_k": float(
                        parameters[index, 0]
                    ),

                    "true_ux": float(
                        parameters[index, 1]
                    ),

                    "true_uy": float(
                        parameters[index, 2]
                    ),

                    "success": int(success),

                    "collision": int(collision),

                    "out_of_bounds": int(
                        out_of_bounds
                    ),

                    "timeout": int(timeout),

                    "steps": step,

                    "simulated_seconds": (
                        step * env.dt
                    ),

                    "reward": (
                        episode_rewards[index].item()
                    ),

                    "checkpoint": str(checkpoint)

                })


            finished |= newly_finished

            if finished.all().item():

                break


    # ======================================
    # Validate evaluation results
    # ======================================

    assert finished.all().item()

    assert len(results) == num_envs

    assert len({

        row["scenario"]

        for row in results

    }) == num_envs

    assert (
        runner.obs_normalizer.count.item()
        == normalizer_count_before
    )

    assert all(

        np.isfinite(row["reward"])

        for row in results

    )

    return results, scenario_signature


# ==========================================
# Verify paired evaluation scenarios
# ==========================================

def verify_scenarios(first, second):

    assert (

        first["geometries"]
        == second["geometries"]

    )

    for key in [
        "positions",
        "targets",
        "parameters"
    ]:

        assert np.array_equal(

            first[key],

            second[key]

        ), f"Scenario mismatch: {key}"


# ==========================================
# Main evaluation
# ==========================================

def main(args):

    if args.num_envs <= 0:

        raise ValueError(
            "Number of environments must be positive"
        )

    torch.set_num_threads(2)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (

        args.output_dir

        / "policy_evaluation.csv"

    )

    if output_path.exists():

        raise FileExistsError(output_path)

    checkpoints = {

        "nominal": args.nominal_checkpoint,

        "randomized": args.randomized_checkpoint

    }

    print("\nT09c Independent PPO Evaluation")

    checkpoints["classical"] = args.classical_checkpoint

    verify_training_runs(checkpoints)

    all_results = []

    for condition in [
        "nominal",
        "randomized"
    ]:

        reference_scenarios = None

        for mode, checkpoint in checkpoints.items():

            results, signature = evaluate(

                mode,

                condition,

                checkpoint,

                args.num_envs,

                args.output_dir

            )

            if reference_scenarios is None:

                reference_scenarios = signature

            else:

                verify_scenarios(
                    reference_scenarios,
                    signature
                )

                print(
                    "Paired scenarios verified: True"
                )

            all_results.extend(results)


    # ======================================
    # Display comparison summary
    # ======================================

    print("\n" + "=" * 80)

    print("T09c INDEPENDENT PPO EVALUATION SUMMARY")

    print("=" * 80)

    for condition in [
        "nominal",
        "randomized"
    ]:

        print(f"\nEvaluation condition: {condition}")

        for mode in checkpoints:

            selected = [

                row for row in all_results

                if row["condition"] == condition

                and row["policy"] == mode

            ]

            count = len(selected)

            print(f"\nPolicy: {mode}")

            print("Episodes:", count)

            for key in [

                "success",

                "collision",

                "out_of_bounds",

                "timeout"

            ]:

                rate = (

                    sum(row[key] for row in selected)

                    / count * 100

                )

                print(f"{key}: {rate:.2f}%")

            print(

                "Mean episode steps:",

                round(np.mean([

                    row["steps"]

                    for row in selected

                ]), 2)

            )

            print(

                "Mean episode reward:",

                round(np.mean([

                    row["reward"]

                    for row in selected

                ]), 4)

            )


    # ======================================
    # Save detailed evaluation results
    # ======================================

    assert len(all_results) == (

        args.num_envs * 2 * len(checkpoints)

    )

    with open(

        output_path,

        "x",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=all_results[0].keys()

        )

        writer.writeheader()

        writer.writerows(all_results)


    print("\nTotal evaluation episodes:", len(all_results))

    print("Paired scenarios: PASSED")

    print("Frozen normalizers: PASSED")

    print("Results saved to:", output_path)

    print("\nT09c INDEPENDENT EVALUATION PASSED")


if __name__ == "__main__":

    main(
        build_parser().parse_args()
    )
