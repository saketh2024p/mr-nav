"""T13d: explicitly partition validation geometries; replay pilot as smoke test.
Run from mr-nav. Existing training/evaluation files are not modified.
"""
import argparse
import ast
import csv
import hashlib
import inspect
import json
import math
import random
import textwrap
from pathlib import Path

import torch
from tqdm import tqdm
from thesis import evaluate_six_policies as ev
from thesis import evaluate_multiseed as multi
from thesis.split_vessel_env import SplitVesselEnv, MANIFEST_PATH, SPLIT_DIR

OUTPUT = multi.ROOT / 'T13d_expanded_validation'
BATCH_SIZE = 128
MANIFEST_HASH = 'f7e95ebb817a1f930bdc5c896d493b12585db65eda8e809acbfdb64c0fe43a3c'
FIELDS = multi.SCENARIO_FIELDS
FLAGS = ('success', 'collision', 'out_of_bounds', 'timeout')


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def plan_batches():
    assert hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest() == MANIFEST_HASH
    rows = read_csv(MANIFEST_PATH)
    names = sorted(r['filename'] for r in rows if r['split'] == 'validation')
    assert len(names) == len(set(names)) == 1974
    assert set(names) == {p.name for p in (SPLIT_DIR / 'validation').iterdir()}
    assert not set(names) & {r['filename'] for r in rows if r['split'] != 'validation'}
    # The original loader used random.Random(2028).sample on sorted filenames.
    pilot = random.Random(2028).sample(names, BATCH_SIZE)
    reference = read_csv(multi.REFERENCE)
    assert set(pilot) == {r['geometry'] for r in reference}
    remaining = sorted(set(names) - set(pilot))
    random.Random(43000).shuffle(remaining)
    batches = [pilot] + [remaining[i:i+BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]
    flat = [g for b in batches for g in b]
    assert len(batches) == 16 and len(batches[-1]) == 54
    assert len(flat) == len(set(flat)) == 1974 and set(flat) == set(names)
    return batches


def explicit_environment(names):
    """Retain the parent manifest/link checks and reproduce its loading buffers."""
    class ExplicitValidationEnv(SplitVesselEnv):
        def _create_sim(self):
            assert self.split == 'validation'
            assert len(names) == self.num_envs == len(set(names))
            self.safe_regions = torch.zeros((self.num_envs, 15000, 2), dtype=torch.long, device=self.device)
            self.binary_imgs_tensor = torch.zeros((self.num_envs, self.sim_height, self.sim_width), dtype=torch.uint8, device=self.device)
            self.rgb_imgs_tensor = torch.zeros((self.num_envs, 3, self.sim_width, self.sim_height), dtype=torch.uint8, device=self.device)
            for idx, name in tqdm(enumerate(names), total=len(names), desc='Loading explicit validation geometries'):
                image = torch.load(self.geometry_directory / name, map_location='cpu', weights_only=True).to(self.device)
                assert tuple(image.shape) == (3, self.sim_width, self.sim_height), name
                self.rgb_imgs_tensor[idx] = image
                safe = torch.nonzero(image[0] == 255)
                assert 0 < len(safe) <= 15000, name
                self.safe_regions[idx, :len(safe), :] = safe
                self.geometry_names.append(name)
            assert self.geometry_names == list(names)
    return ExplicitValidationEnv


def offset_seed_call(function, call_name, offset):
    """Clone one existing function with exactly one guarded seed-call adjustment.
    The original source file is never edited. Offset zero preserves pilot seeds.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == call_name]
    if len(calls) != 1 or len(calls[0].args) != 1 or calls[0].keywords:
        raise RuntimeError(f'Unexpected seed call in {function.__name__}: {call_name}')
    call = calls[0]
    call.args[0] = ast.BinOp(left=call.args[0], op=ast.Add(), right=ast.Constant(offset))
    ast.fix_missing_locations(tree)
    namespace = {}
    exec(compile(tree, inspect.getsourcefile(function) or '<seed adapter>', 'exec'), function.__globals__, namespace)
    return namespace[function.__name__]


def validate_results(path, names):
    rows = read_csv(path)
    assert len(rows) == len(names) * len(multi.POLICIES) * len(multi.CONDITIONS), path
    groups = {}
    for r in rows:
        assert r['condition'] in multi.CONDITIONS and r['policy'] in multi.POLICIES
        assert r['geometry'] in names
        key = (r['condition'], r['geometry'])
        group = groups.setdefault(key, {})
        assert r['policy'] not in group, key
        group[r['policy']] = r
        for flag in FLAGS:
            multi.flag(r[flag])
    assert set(groups) == {(c, g) for c in multi.CONDITIONS for g in names}
    signatures = {}
    for key, group in groups.items():
        assert set(group) == set(multi.POLICIES), key
        sig = tuple(group['prior'][f] for f in ('scenario', *FIELDS))
        assert all(tuple(r[f] for f in ('scenario', *FIELDS)) == sig for r in group.values()), key
        signatures[key] = sig
    return rows, signatures


def verify_pilot(rows, seed):
    path = multi.REFERENCE if seed == 42 else multi.OUTPUT / f'seed_{seed}/policy_evaluation.csv'
    def key(r):
        return r['condition'], r['policy'], r['geometry']
    reference = {key(r): r for r in read_csv(path)}
    assert len(reference) == len(rows) == 1536
    for r in rows:
        old = reference[key(r)]
        assert all(r[f] == old[f] for f in ('scenario', *FIELDS)), key(r)
        assert all(multi.flag(r[f]) == multi.flag(old[f]) for f in FLAGS), key(r)
        assert int(float(r['steps'])) == int(float(old['steps'])), key(r)
        assert math.isclose(float(r['reward']), float(old['reward']), abs_tol=1e-4, rel_tol=1e-5), key(r)
    print(f'Seed {seed}: original pilot outcome replay PASSED', flush=True)


def run_batch(seed, batch, batches, paths):
    names = batches[batch]
    dest = OUTPUT / f'seed_{seed}' / f'batch_{batch:02d}'
    if dest.exists():
        raise FileExistsError(f'{dest} exists; preserve and inspect before rerunning.')
    # Independent seed blocks by batch, identical across controllers and training seeds.
    offset = 10000 * batch
    original = (ev.SplitVesselEnv, ev.generate_parameters, ev.evaluate, ev.EVALUATION_SEED)
    try:
        ev.SplitVesselEnv = explicit_environment(names)
        ev.generate_parameters = offset_seed_call(original[1], 'np.random.default_rng', offset)
        ev.evaluate = offset_seed_call(original[2], 'torch.manual_seed', offset)
        ev.EVALUATION_SEED = original[3] + offset
        args = ['--num-envs', str(len(names)), '--output-dir', str(dest)]
        for mode, path in paths[seed].items():
            arg = '--gru-policy-checkpoint' if mode == 'gru' else f'--{mode}-checkpoint'
            args.extend([arg, str(path)])
        dest.parent.mkdir(parents=True, exist_ok=True)
        ev.main(ev.build_parser().parse_args(args))
    finally:
        ev.SplitVesselEnv, ev.generate_parameters, ev.evaluate, ev.EVALUATION_SEED = original
    rows, sig = validate_results(dest / 'policy_evaluation.csv', names)
    if batch == 0:
        verify_pilot(rows, seed)
    for other in (42, 43, 44):
        other_path = OUTPUT / f'seed_{other}' / f'batch_{batch:02d}' / 'policy_evaluation.csv'
        if other != seed and other_path.is_file():
            _, other_sig = validate_results(other_path, names)
            assert sig == other_sig, (batch, seed, other)
    print(f'Seed {seed}, batch {batch}: {len(names)} geometries, {len(rows)} paired outcomes PASSED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    parser.add_argument('--batch', type=int, choices=range(16), default=0, help='Zero-based batch index')
    args = parser.parse_args()
    batches = plan_batches()
    print('Validation geometry plan: 1974 unique geometries in 16 nonoverlapping batches PASSED')
    paths = {seed: multi.checkpoints(seed) for seed in (42, 43, 44)}
    multi.verify_training(paths)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan = {'manifest_sha256': MANIFEST_HASH, 'batch_size': BATCH_SIZE,
            'batch_seed_offset': 10000, 'batches': batches}
    plan_path = OUTPUT / 'batch_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan, 'Existing batch plan differs'
    else:
        with plan_path.open('x') as f:
            json.dump(plan, f, indent=2)
    run_batch(args.seed, args.batch, batches, paths)
    print('\nT13d VALIDATION BATCH SUMMARY')
    print('Training seed:', args.seed)
    print('Batch index:', args.batch)
    print('Geometries:', len(batches[args.batch]))
    print('Paired outcomes:', len(batches[args.batch]) * 12)
    print('Output:', OUTPUT)
    print('T13d VALIDATION BATCH PASSED')


if __name__ == '__main__':
    main()
