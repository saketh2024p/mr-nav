"""T12d: replicate T11b oracle-switch schedules for PPO seeds 43 and 44.
Run from the mr-nav repository. No training, no changes to existing results.
"""
import argparse
import csv
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from thesis import delayed_oracle as replay
from thesis import evaluate_multiseed as multi

OUTPUT = multi.ROOT / 'T12d_multiseed_oracle'
SEEDS = (42, 43, 44)


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_same_outcome(a, b):
    assert a['scenario'] == b['scenario'] and a['geometry'] == b['geometry']
    assert a['steps'] == b['steps'], (a, b)
    assert all(a[f] == b[f] for f in replay.FLAGS), (a, b)
    assert math.isclose(a['reward'], b['reward'], abs_tol=1e-4, rel_tol=1e-5)


def summarize(rows, baseline, delay):
    assert len(rows) == replay.N
    assert {r['scenario'] for r in rows} == set(baseline)
    prior_successes = sum(b['success'] for b in baseline.values())
    for r in rows:
        b = baseline[r['scenario']]
        assert r['switched'] == int(delay is not None and b['steps'] > delay)
        assert r['geometry'] == b['geometry']
        if not r['switched']:
            check_same_outcome(r, b)
    wins = sum(r['success'] and not baseline[r['scenario']]['success'] for r in rows)
    losses = sum(not r['success'] and baseline[r['scenario']]['success'] for r in rows)
    successes = sum(r['success'] for r in rows)
    assert successes == prior_successes + wins - losses
    return dict(delay_steps='never' if delay is None else delay,
                episodes=replay.N, switched=sum(r['switched'] for r in rows),
                successes=successes, success_pct=100*successes/replay.N,
                rescued=wins, harmed=losses,
                mean_steps=sum(r['steps'] for r in rows)/replay.N)


def run_seed(seed, paths):
    dest = OUTPUT / f'seed_{seed}'
    if dest.exists():
        raise FileExistsError(f'{dest} exists; preserve and inspect before rerunning.')
    source = multi.OUTPUT / f'seed_{seed}/policy_evaluation.csv'
    # Existing functions resolve these globals at runtime. Restore even on failure.
    original = replay.SOURCE, replay.CHECKPOINTS, replay.HASHES
    replay.SOURCE = source
    replay.CHECKPOINTS = {m: paths[m] for m in ('prior', 'oracle')}
    try:
        replay.HASHES = {m: multi.metadata(p, 'training_summary.json')['final_model_hash']
                         for m, p in replay.CHECKPOINTS.items()}
        refs = replay.load_reference()
        all_rows, summaries = [], []
        max_error = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            for delay in replay.DELAYS:
                rows, trace, scenarios, theta, error = replay.run(
                    delay, refs, Path(tmp), prior_trace=None if delay is None else prior_trace)
                max_error = max(max_error, error)
                if delay is None:
                    prior_trace, prior_scenarios, prior_theta = trace, scenarios, theta
                    baseline = {r['scenario']: r for r in rows}
                else:
                    assert [r['scenario'] for r in scenarios] == [r['scenario'] for r in prior_scenarios]
                    assert np.array_equal(theta, prior_theta)
                summary = summarize(rows, baseline, delay)
                summaries.append(summary)
                all_rows.extend(rows)
                print(f"Seed {seed}, delay {summary['delay_steps']}: "
                      f"success={summary['successes']}/{replay.N}, switched={summary['switched']}, "
                      f"rescued={summary['rescued']}, harmed={summary['harmed']}", flush=True)
        assert len(all_rows) == replay.N * len(replay.DELAYS)
        assert len({(r['delay_steps'], r['scenario']) for r in all_rows}) == len(all_rows)
        dest.mkdir(parents=True, exist_ok=False)
        write_csv(dest / 'interventions.csv', all_rows)
        write_csv(dest / 'delay_summary.csv', summaries)
        np.savez_compressed(dest / 'prior_measurements.npz',
            scenario=np.array([r['scenario'] for r in prior_scenarios]),
            geometry=np.array([r['geometry'] for r in prior_scenarios]),
            true_parameters=prior_theta, dt=np.array(.1),
            **{k: torch.stack([f[k] for f in prior_trace]).numpy()
               for k in ('angle', 'velocity', 'valid', 'done')})
        print(f'Seed {seed}: endpoint and prefix checks PASSED; max velocity error={max_error}', flush=True)
    finally:
        replay.SOURCE, replay.CHECKPOINTS, replay.HASHES = original


def report():
    print('\nT12d MULTI-SEED ORACLE RECOVERY SUMMARY')
    print('seed,prior_successes,prior_failures,ever_rescued,never_rescued_on_grid,nonmonotonic')
    total = 0
    for seed in SEEDS:
        directory = replay.OUTPUT if seed == 42 else OUTPUT / f'seed_{seed}'
        if not (directory / 'interventions.csv').is_file():
            continue
        rows = read_csv(directory / 'interventions.csv')
        cases = {(r['scenario'], r['delay_steps']): r for r in rows}
        ids = {r['scenario'] for r in rows}
        delays = [d for d in replay.DELAYS if d is not None]
        assert len(ids) == replay.N
        assert len(rows) == len(cases) == replay.N*len(replay.DELAYS)
        assert set(cases) == {(s,d) for s in ids for d in ('never', *map(str,delays))}
        fails = {s for s in ids if not multi.flag(cases[s,'never']['success'])}
        rescued, nonmonotonic = set(), set()
        for s in fails:
            active = [d for d in delays if multi.flag(cases[s,str(d)]['switched'])]
            if any(multi.flag(cases[s,str(d)]['success']) for d in active):
                rescued.add(s)
            if any(a<b and not multi.flag(cases[s,str(a)]['success']) and
                   multi.flag(cases[s,str(b)]['success']) for a in active for b in active):
                nonmonotonic.add(s)
        print(f'{seed},{replay.N-len(fails)},{len(fails)},{len(rescued)},'
              f'{len(fails)-len(rescued)},{len(nonmonotonic)}')
        total += len(rows)
    print('\nseed,delay_steps,episodes,switched,successes,success_pct,rescued,harmed,mean_steps')
    for seed in SEEDS:
        directory = replay.OUTPUT if seed == 42 else OUTPUT / f'seed_{seed}'
        if not (directory / 'delay_summary.csv').is_file():
            continue
        for r in read_csv(directory / 'delay_summary.csv'):
            print(','.join([str(seed)] + [r[k] for k in ('delay_steps','episodes','switched','successes','success_pct','rescued','harmed','mean_steps')]))
    print('Available oracle schedule outcomes:', total)
    if total == 3072:
        print('T12d MULTI-SEED ORACLE RECOVERY PASSED')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, choices=(43,44), default=[43,44])
    args = parser.parse_args()
    assert len(set(args.seeds)) == len(args.seeds)
    torch.set_num_threads(2)
    paths = {s: multi.checkpoints(s) for s in SEEDS}
    multi.verify_training(paths)
    signature, counts = multi.read_results(multi.REFERENCE)
    assert counts == multi.EXPECTED_42
    for seed in args.seeds:
        sig, _ = multi.read_results(multi.OUTPUT / f'seed_{seed}/policy_evaluation.csv')
        assert sig == signature, seed
        run_seed(seed, paths[seed])
    report()


if __name__ == '__main__':
    main()
