"""T18a: fixed-learning-rate warm-start PPO, matched to T17b at 51 iterations.
Run from mr-nav: python -m thesis.train_conservative_ppo --case oracle_to_classical --seed 42 --smoke
Original checkpoints and T16a/T17b outputs are read-only.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from cfg.vessel_env_cfg import VesselEnvCfg, VesselEnvActorCriticCfg
from cfg.alg_cfg import PPOCfg, RunnerCfg
from thesis.normalized_runner import NormalizedOnPolicyRunner
from thesis.split_vessel_env import SplitVesselEnv
from thesis.adaptive_vessel_env import AdaptiveVesselEnv
from thesis.gru_adaptive_vessel_env import GRUAdaptiveVesselEnv
from thesis.dynamics_control_env import OracleVesselEnv, ConstantPriorVesselEnv
from thesis.train_ppo import model_fingerprint, set_seed
from thesis.evaluate_multiseed import checkpoints, metadata
from thesis.evaluate_fixed_policy_inputs import state_hash

CASES = {
    'oracle_to_classical': ('oracle', 'classical'),
    'continued_classical': ('classical', 'classical'),
    'continued_prior': ('prior', 'prior'),
    'continued_randomized': ('randomized', 'randomized'),
}
N = 512
STEPS = 48
PARENT_TRANSITIONS = 12288000
PARENT_COUNT = 12288512
LR = 1e-4
GEOMETRY_SEED = 42
GRU_PATH = Path('thesis/results/T09d_gru_training/best_gru.pt')
MANIFEST = Path('thesis/geometry_split_manifest.csv')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


def equal_state(module, expected):
    actual = module.state_dict()
    return set(actual) == set(expected) and all(
        torch.equal(actual[k].detach().cpu(), expected[k].detach().cpu())
        for k in actual)


def verify_gru(env, cfg):
    assert digest(GRU_PATH) == cfg['gru_checkpoint_hash']
    assert model_fingerprint(env.estimator.model) == cfg['gru_state_hash']
    assert not env.estimator.model.training
    assert not any(p.requires_grad for p in env.estimator.model.parameters())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=tuple(CASES), required=True)
    parser.add_argument('--seed', choices=(42, 43, 44), type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    source, target = CASES[args.case]
    iterations = 3 if args.smoke else 51
    stage2_seed = 1000 + args.seed
    expected = N * STEPS * iterations
    expected_count = PARENT_COUNT + N + expected
    paths = checkpoints(args.seed)
    parent = paths[source]
    parent_cfg = metadata(parent, 'training_config.json')
    parent_summary = metadata(parent, 'training_summary.json')
    target_cfg = metadata(paths[target], 'training_config.json')
    parent_geometries = metadata(parent, 'training_geometries.json')['geometry_names']
    assert parent_geometries == metadata(paths[target], 'training_geometries.json')['geometry_names']
    assert len(parent_geometries) == len(set(parent_geometries)) == N
    manifest_hash = digest(MANIFEST)
    obs_size = 77 if target == 'randomized' else 80
    for cfg, mode in ((parent_cfg, source), (target_cfg, target)):
        assert cfg['seed'] == args.seed and cfg['mode'] == mode
        assert cfg['dataset_split'] == 'train' and cfg['randomized_dynamics']
        assert cfg['geometry_seed'] == GEOMETRY_SEED
        assert cfg['geometry_manifest_hash'] == manifest_hash
        assert cfg['num_envs'] == N and cfg['steps_per_env'] == STEPS
        assert cfg['batch_size'] == N * STEPS and cfg['iterations'] == 500
        assert cfg['expected_transitions'] == PARENT_TRANSITIONS
        assert cfg['observation_size'] == obs_size
        assert cfg['k_range'] == [.5, 1.5]
        assert cfg['flow_x_range'] == cfg['flow_y_range'] == [-1., 1.]
    assert parent_summary['actual_transitions'] == PARENT_TRANSITIONS
    assert parent_summary['normalizer_count'] == PARENT_COUNT
    parent_digest = digest(parent)
    saved = torch.load(parent, map_location='cpu', weights_only=True)
    assert saved['iter'] == 499
    assert saved['obs_norm_state_dict']['count'].item() == PARENT_COUNT

    torch.set_num_threads(2)
    set_seed(stage2_seed)
    env_cfg = VesselEnvCfg()
    env_cfg.num_envs = N
    base = SplitVesselEnv(env_cfg, split='train', geometry_seed=GEOMETRY_SEED,
                          randomize=True)
    assert base.geometry_names == parent_geometries
    assert math.isclose(base.dt, target_cfg['dt'])
    assert base.max_episode_length == target_cfg['max_episode_length']
    assert math.isclose(env_cfg.noise_level, target_cfg['noise_level'])
    if target == 'classical':
        env = AdaptiveVesselEnv(base)
    elif target == 'gru':
        env = GRUAdaptiveVesselEnv(base, checkpoint_path=GRU_PATH)
        verify_gru(env, target_cfg)
    elif target == 'prior':
        env = ConstantPriorVesselEnv(base)
    elif target == 'oracle':
        env = OracleVesselEnv(base)
    else:
        env = base
    assert env.num_obs == env.num_actor_input == env.num_critic_input == obs_size
    actor_cfg = VesselEnvActorCriticCfg()
    ppo_cfg = PPOCfg()
    for key, value in {
        'actor_hidden_dims': actor_cfg.actor_hidden_dims,
        'critic_hidden_dims': actor_cfg.critic_hidden_dims,
        'learning_rate': ppo_cfg.learning_rate,
        'learning_epochs': ppo_cfg.num_learning_epochs,
        'mini_batches': ppo_cfg.num_mini_batches,
        'gamma': ppo_cfg.gamma, 'gae_lambda': ppo_cfg.gae_lambda,
        'clip_param': ppo_cfg.clip_param, 'entropy_coef': ppo_cfg.entropy_coef,
    }.items():
        assert target_cfg[key] == value, (key, target_cfg[key], value)
    assert ppo_cfg.schedule == 'adaptive'
    ppo_cfg.learning_rate = LR
    # Only the learning-rate schedule changes relative to T16a.
    ppo_cfg.schedule = 'fixed'
    runner_cfg = RunnerCfg()
    runner_cfg.batch_size = N * STEPS
    runner_cfg.save_interval = 1 if args.smoke else 25
    assert runner_cfg.empirical_normalization
    root = Path('thesis/results') / ('T18a_conservative_smoke' if args.smoke else 'T18a_conservative')
    dest = root / args.case / f'seed_{args.seed}'
    dest.mkdir(parents=True, exist_ok=False)
    runner_cfg.log_dir = str(dest)
    set_seed(stage2_seed)
    runner = NormalizedOnPolicyRunner(env, actor_cfg, ppo_cfg, runner_cfg, visualize=False)
    run_dir = Path(runner.log_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    actor = runner.alg.actor_critic
    norm = runner.obs_normalizer
    # Load only tensors, not optimizer moments or the old iteration counter.
    actor.load_state_dict(saved['model_state_dict'], strict=True)
    norm.load_state_dict(saved['obs_norm_state_dict'], strict=True)
    assert equal_state(actor, saved['model_state_dict'])
    assert equal_state(norm, saved['obs_norm_state_dict'])
    initial_hash = model_fingerprint(actor)
    assert initial_hash == parent_summary['final_model_hash']
    initial_norm_hash = state_hash(norm)
    assert norm.count.item() == PARENT_COUNT
    assert norm.mean.shape == (obs_size,)
    assert norm.until is None or expected_count <= norm.until
    assert len(runner.alg.optimizer.state) == 0
    assert runner.current_learning_iteration == runner.tot_timesteps == 0
    assert math.isclose(runner.alg.learning_rate, LR)
    assert all(math.isclose(g['lr'], LR) for g in runner.alg.optimizer.param_groups)
    assert runner.alg.schedule == 'fixed'
    save_json(run_dir / 'training_config.json', dict(
        case=args.case, parent_mode=source, mode=target, seed=args.seed,
        stage2_seed=stage2_seed, geometry_seed=GEOMETRY_SEED, dataset_split='train',
        geometry_manifest_hash=manifest_hash, num_envs=N, steps_per_env=STEPS,
        batch_size=N*STEPS, iterations=iterations, expected_transitions=expected,
        parent_transitions=PARENT_TRANSITIONS, total_training_transitions=PARENT_TRANSITIONS+expected,
        parent_checkpoint=str(parent), parent_checkpoint_sha256=parent_digest,
        pretrained_weights=True, initial_model_hash=initial_hash,
        initial_normalizer_hash=initial_norm_hash, initial_normalizer_count=PARENT_COUNT,
        observation_size=obs_size, optimizer_strategy='fresh_adam',
        normalizer_strategy='restore_and_update', initial_learning_rate=LR,
        learning_rate_schedule=ppo_cfg.schedule, device=str(env.device), cpu_threads=2,
        target_stage1_config=target_cfg, smoke=args.smoke))
    save_json(run_dir / 'training_geometries.json', dict(geometry_names=base.geometry_names))
    print('Pretrained weights, normalizer, geometry order and fresh optimizer: PASSED', flush=True)
    # Explicitly match the stage-two RNG starting point between arms.
    set_seed(stage2_seed)
    start = time.perf_counter()
    try:
        runner.learn(iterations)
    finally:
        if runner.writer is not None:
            runner.writer.close()
    runtime = time.perf_counter() - start
    final_path = run_dir / f'model_{iterations-1}.pt'
    final = torch.load(final_path, map_location='cpu', weights_only=True)
    final_hash = model_fingerprint(actor)
    assert runner.tot_timesteps == expected
    assert runner.alg.schedule == 'fixed'
    assert math.isclose(runner.alg.learning_rate, LR)
    assert all(math.isclose(g['lr'], LR) for g in runner.alg.optimizer.param_groups)
    assert all(math.isclose(g['lr'], LR) for g in final['optimizer_state_dict']['param_groups'])
    assert runner.current_learning_iteration == final['iter'] == iterations - 1
    assert final_hash != initial_hash
    assert all(torch.isfinite(v).all().item() for v in actor.state_dict().values())
    assert equal_state(actor, final['model_state_dict'])
    assert equal_state(norm, final['obs_norm_state_dict'])
    assert all(torch.isfinite(v).all().item() for v in norm.state_dict().values())
    assert norm.count.item() == expected_count
    assert digest(parent) == parent_digest
    if target == 'gru':
        verify_gru(env, target_cfg)
    summary = dict(case=args.case, seed=args.seed, stage2_seed=stage2_seed,
        smoke=args.smoke, actual_transitions=runner.tot_timesteps,
        total_training_transitions=PARENT_TRANSITIONS+expected,
        normalizer_count=norm.count.item(), expected_normalizer_count=expected_count,
        parent_checkpoint_unchanged=True, pretrained_weights_matched=True,
        optimizer_reset_verified=True, checkpoint_matches=True, finite_parameters=True,
        normalizer_saved=True, weights_changed=True, initial_model_hash=initial_hash,
        final_model_hash=final_hash, final_normalizer_hash=state_hash(norm),
        runtime_seconds=runtime, final_learning_rate=runner.alg.learning_rate,
        fixed_learning_rate_verified=True,
        checkpoint=str(final_path))
    save_json(run_dir / 'training_summary.json', summary)
    print('\nT18a CONSERVATIVE FINE-TUNING SUMMARY')
    for key, value in summary.items():
        print(f'{key}: {value}')
    print('T18a CONSERVATIVE FINE-TUNING PASSED')


if __name__ == '__main__':
    main()
