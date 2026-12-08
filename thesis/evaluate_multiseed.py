"""T12b: reuse the six-policy evaluator on matched validation cases."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path('thesis/results')
POLICIES = ('nominal', 'randomized', 'classical', 'gru', 'oracle', 'prior')
CONDITIONS = ('nominal', 'randomized')
SEED42_ROOTS = ('T08d_expanded_pilot', 'T08d_expanded_pilot',
                'T09c_classical_expanded', 'T09d_gru_expanded',
                'T10b_control_expanded', 'T10b_control_expanded')
REFERENCE = ROOT / 'T10c_six_policy_evaluation/policy_evaluation.csv'
OUTPUT = ROOT / 'T12b_multiseed_evaluation'
SCENARIO_FIELDS = ('geometry', 'start_x', 'start_y', 'target_x', 'target_y',
                   'true_k', 'true_ux', 'true_uy')
MATCH_FIELDS = ('mode', 'geometry_seed', 'dataset_split', 'num_envs',
                'steps_per_env', 'batch_size', 'iterations',
                'expected_transitions', 'observation_size',
                'actor_hidden_dims', 'critic_hidden_dims', 'learning_rate',
                'learning_epochs', 'mini_batches', 'gamma', 'gae_lambda',
                'clip_param', 'entropy_coef', 'noise_level', 'dt',
                'max_episode_length', 'randomized_dynamics', 'k_range',
                'flow_x_range', 'flow_y_range', 'geometry_manifest_hash',
                'observation_source', 'pretrained_weights')
EXPECTED_42 = {'nominal': (117, 121, 117, 119, 121, 123),
               'randomized': (109, 112, 112, 109, 115, 114)}


def checkpoints(seed):
    result = {}
    for mode, seed42_root in zip(POLICIES, SEED42_ROOTS):
        root = ROOT / (seed42_root if seed == 42 else 'T12a_multiseed')
        candidates = sorted((root / mode / f'seed_{seed}').rglob('model_499.pt'))
        assert len(candidates) == 1, (seed, mode, candidates)
        result[mode] = candidates[0]
    return result


def metadata(path, name):
    return json.loads((path.parent / name).read_text())


def verify_training(paths_by_seed):
    reference = paths_by_seed[42]
    hashes = {}
    for seed, paths in paths_by_seed.items():
        hashes[seed] = {}
        for mode, path in paths.items():
            cfg = metadata(path, 'training_config.json')
            ref = metadata(reference[mode], 'training_config.json')
            assert cfg['seed'] == seed and cfg['mode'] == mode, (seed, mode)
            for field in MATCH_FIELDS:
                # Original seed-42 baselines predate the observation_source metadata.
                if field == 'observation_source' and mode in ('nominal', 'randomized'):
                    expected = ref.get(field, 'navigation_only')
                    actual = cfg.get(field, 'navigation_only') if seed == 42 else cfg[field]
                    assert actual == expected == 'navigation_only', (seed, mode, field)
                else:
                    assert cfg[field] == ref[field], (seed, mode, field)
            geometry = metadata(path, 'training_geometries.json')['geometry_names']
            ref_geometry = metadata(reference[mode], 'training_geometries.json')['geometry_names']
            assert len(geometry) == 512 and geometry == ref_geometry, (seed, mode)
            summary = metadata(path, 'training_summary.json')
            assert summary['actual_transitions'] == 12288000
            assert summary['normalizer_count'] == 12288512
            for field in ('weights_changed', 'finite_parameters', 'checkpoint_matches', 'normalizer_saved'):
                assert summary[field] is True, (seed, mode, field)
            assert cfg['initial_model_hash'] == summary['initial_model_hash']
            hashes[seed][mode] = cfg['initial_model_hash']
            if mode == 'gru':
                for field in ('gru_checkpoint_hash', 'gru_state_hash'):
                    assert cfg[field] == ref[field], (seed, mode, field)
        h = hashes[seed]
        assert h['nominal'] == h['randomized']
        assert h['classical'] == h['gru'] == h['oracle'] == h['prior']
    for mode in ('nominal', 'classical'):
        assert len({h[mode] for h in hashes.values()}) == len(hashes), mode
    print('Cross-seed training configurations, geometries and initialization checks: PASSED', flush=True)


def flag(value):
    value = str(value).strip().lower()
    if value in ('1', '1.0', 'true'):
        return 1
    if value in ('0', '0.0', 'false'):
        return 0
    raise ValueError(value)


def read_results(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1536, path
    groups = {}
    for row in rows:
        c, p, s = row['condition'], row['policy'], row['scenario']
        assert c in CONDITIONS and p in POLICIES, (c, p)
        group = groups.setdefault((c, s), {})
        assert p not in group, (c, p, s)
        group[p] = row
    signatures = {}
    counts = {}
    for c in CONDITIONS:
        cases = [(key, group) for key, group in groups.items() if key[0] == c]
        assert len(cases) == 128, (path, c)
        for key, group in cases:
            assert set(group) == set(POLICIES), key
            signature = tuple(group['prior'][f] for f in SCENARIO_FIELDS)
            for row in group.values():
                assert tuple(row[f] for f in SCENARIO_FIELDS) == signature, key
            signatures[key] = signature
        counts[c] = tuple(sum(flag(g[p]['success']) for _, g in cases) for p in POLICIES)
    return signatures, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, choices=(43, 44), default=[43, 44])
    args = parser.parse_args()
    assert len(set(args.seeds)) == len(args.seeds)
    paths = {s: checkpoints(s) for s in (42, 43, 44)}
    verify_training(paths)
    ref, counts42 = read_results(REFERENCE)
    assert counts42 == EXPECTED_42, counts42
    for seed in args.seeds:
        dest = OUTPUT / f'seed_{seed}'
        if dest.exists():
            raise FileExistsError(f'{dest} already exists; preserve it and inspect before rerunning.')
        command = [sys.executable, '-m', 'thesis.evaluate_six_policies',
                   '--num-envs', '128', '--output-dir', str(dest)]
        for mode, path in paths[seed].items():
            arg = '--gru-policy-checkpoint' if mode == 'gru' else f'--{mode}-checkpoint'
            command.extend([arg, str(path)])
        print(f'\nEvaluating training seed {seed}', flush=True)
        subprocess.run(command, check=True)
        signature, _ = read_results(dest / 'policy_evaluation.csv')
        assert signature == ref, f'Seed {seed}: scenario signatures differ from seed 42'
        print(f'Seed {seed}: 1536 outcomes and cross-seed scenario match PASSED', flush=True)

    print('\nT12b MULTI-SEED NAVIGATION SUMMARY')
    print('seed,condition,' + ','.join(POLICIES))
    evaluated = 0
    for seed in (42, 43, 44):
        path = REFERENCE if seed == 42 else OUTPUT / f'seed_{seed}/policy_evaluation.csv'
        if not path.is_file():
            continue
        signature, counts = read_results(path)
        assert signature == ref, seed
        for condition in CONDITIONS:
            print(f'{seed},{condition},' + ','.join(map(str, counts[condition])))
        evaluated += 1
    print('Counts shown as successes out of 128 per policy and condition.')
    print('Verified seeds:', evaluated)
    print('Verified evaluation outcomes:', evaluated * 1536)
    if evaluated == 3:
        print('T12b MULTI-SEED SCENARIO MATCH PASSED')


if __name__ == '__main__':
    main()
