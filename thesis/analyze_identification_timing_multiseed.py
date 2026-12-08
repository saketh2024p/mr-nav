"""T12e: replicate T11c identification timing on prior traces for seeds 43 and 44."""
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from thesis.online_estimator import OnlineDynamicsEstimator
from thesis.online_gru_estimator import OnlineGRUEstimator, DEFAULT_CHECKPOINT
from thesis.train_ppo import model_fingerprint

from thesis import evaluate_multiseed as multi

ROOT = multi.ROOT
ORACLE = ROOT / "T12d_multiseed_oracle"
OUTPUT = ROOT / "T12e_multiseed_timing"
SEEDS = (42, 43, 44)
EXPECTED = {42: (114, 115, 7, 2), 43: (119, 116, 1, 0), 44: (118, 108, 4, 1)}
DELAYS = (0, 10, 20, 50, 100, 200, 500)
METHODS = ('classical', 'gru')
TOL = 0.1
STRIDE = 5
CONSECUTIVE = 3


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(seed, source, output, gru_config):
    import json
    expected_prior, expected_oracle, expected_rescued, expected_nonmonotonic = EXPECTED[seed]
    torch.set_num_threads(2)
    if output.exists():
        raise FileExistsError(output)
    with np.load(source / 'prior_measurements.npz', allow_pickle=False) as z:
        scenario = z['scenario'].astype(str)
        geometry = z['geometry'].astype(str)
        truth = z['true_parameters']
        angle, velocity = z['angle'], z['velocity']
        valid, done = z['valid'], z['done']
        dt = float(z['dt'])
    T, N = valid.shape
    assert N == 128 and len(set(scenario)) == N
    assert len(set(geometry)) == N and np.isclose(dt, .1)
    assert angle.shape == (T, N) and velocity.shape == (T, N, 2)
    assert truth.shape == (N, 3) and done.shape == valid.shape
    assert valid.dtype == done.dtype == np.bool_
    assert np.all(done.sum(axis=0) == 1)
    terminal = done.argmax(axis=0) + 1
    assert np.array_equal(valid, np.arange(1, T+1)[:, None] < terminal[None, :])
    assert np.isfinite(truth).all() and np.isfinite(angle[valid]).all() and np.isfinite(velocity[valid]).all()
    with (source / 'interventions.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    cases = {}
    for r in rows:
        d = r['delay_steps']
        key = (r['scenario'], d)
        assert key not in cases
        cases[key] = r
    assert set(cases) == {(s, d) for s in scenario for d in ('never', *map(str, DELAYS))}
    prior = np.array([int(cases[s, 'never']['success']) for s in scenario], dtype=bool)
    assert prior.sum() == expected_prior
    assert sum(int(cases[s, '0']['success']) for s in scenario) == expected_oracle
    for i, s in enumerate(scenario):
        for d in ('never', *map(str, DELAYS)):
            r = cases[s, d]
            assert r['geometry'] == geometry[i]
            assert np.allclose([float(r[x]) for x in ('true_k','true_ux','true_uy')], truth[i], atol=1e-6, rtol=0)
            expected_switch = d != 'never' and terminal[i] > int(d)
            assert int(r['switched']) == int(expected_switch)
            if not expected_switch:
                assert int(r['steps']) == terminal[i]
                assert int(r['success']) == int(prior[i])
    cfg = json.loads(gru_config.read_text())
    assert hashlib.sha256(Path(DEFAULT_CHECKPOINT).read_bytes()).hexdigest() == cfg['gru_checkpoint_hash']
    estimators = {'classical': OnlineDynamicsEstimator(N), 'gru': OnlineGRUEstimator(N)}
    assert model_fingerprint(estimators['gru'].model) == cfg['gru_state_hash']
    confirmations = {m: np.full(N, -1, dtype=int) for m in METHODS}
    streak = {m: np.zeros(N, dtype=int) for m in METHODS}
    horizon_rows = []
    with torch.no_grad():
        for j in range(T):
            t = j + 1
            mask = torch.from_numpy(valid[j])
            for m, estimator in estimators.items():
                estimator.update(torch.from_numpy(angle[j]), torch.from_numpy(velocity[j]), mask)
                if t % STRIDE:
                    continue
                estimate = estimator.estimate().cpu().numpy()
                assert np.isfinite(estimate).all()
                accurate = valid[j] & (np.abs(estimate - truth) <= TOL).all(axis=1)
                streak[m] = np.where(accurate, streak[m] + 1, 0)
                new = (streak[m] >= CONSECUTIVE) & (confirmations[m] < 0)
                confirmations[m][new] = t
                horizon_rows.append(dict(method=m, step=t, seconds=t*dt, eligible=int(valid[j].sum()), joint_accurate=int(accurate.sum()), cumulative_confirmed=int((confirmations[m]>=0).sum())))
    for m, estimator in estimators.items():
        assert np.array_equal(estimator.count.cpu().numpy(), terminal - 1)
        assert np.all((confirmations[m] == -1) | (confirmations[m] < terminal))
    # Rescue: prior failure, actual switch, successful intervention. Nonmonotonicity is allowed.
    scenario_rows, timing_rows, delay_rows = [], [], []
    for i, s in enumerate(scenario):
        active_delays = [d for d in DELAYS if int(cases[s,str(d)]['switched'])]
        successful_delays = [d for d in active_delays if int(cases[s,str(d)]['success'])]
        rescue_delays = successful_delays if not prior[i] else []
        nonmonotonic = any(a < b and not int(cases[s,str(a)]['success']) and int(cases[s,str(b)]['success']) for a in active_delays for b in active_delays)
        scenario_rows.append(dict(scenario=s, geometry=geometry[i], prior_success=int(prior[i]), prior_terminal_step=int(terminal[i]), margin=2*float(truth[i,0])-float(np.linalg.norm(truth[i,1:])), active_delays=';'.join(map(str,active_delays)), successful_delays=';'.join(map(str,successful_delays)), rescue_delays=';'.join(map(str,rescue_delays)), nonmonotonic=int(nonmonotonic)))
        for m in METHODS:
            c = int(confirmations[m][i])
            compatible = [d for d in rescue_delays if c >= 0 and c <= d]
            timing_rows.append(dict(scenario=s, method=m, prior_success=int(prior[i]), prior_terminal_step=int(terminal[i]), confirmation_step=c if c>=0 else '', confirmation_seconds=c*dt if c>=0 else '', ever_rescued=int(bool(rescue_delays)), latest_tested_rescue_step=max(rescue_delays) if rescue_delays else '', compatible_rescue=int(bool(compatible)), compatible_rescue_delays=';'.join(map(str,compatible)), observed_grid_slack_steps=max(rescue_delays)-c if rescue_delays and c>=0 else ''))
    for d in DELAYS:
        for m in METHODS:
            switched = np.array([int(cases[s,str(d)]['switched']) for s in scenario], dtype=bool)
            success = np.array([int(cases[s,str(d)]['success']) for s in scenario], dtype=bool)
            rescue = ~prior & switched & success
            confirmed = (confirmations[m]>=0) & (confirmations[m]<=d)
            delay_rows.append(dict(delay_steps=d, seconds=d*dt, method=m, active=int(switched.sum()), active_prior_failures=int((switched & ~prior).sum()), confirmed_active=int((confirmed & switched).sum()), rescued=int(rescue.sum()), rescued_confirmed_by_switch=int((rescue & confirmed).sum())))
    failed = [r for r in scenario_rows if not r['prior_success']]
    assert sum(bool(r['rescue_delays']) for r in failed) == expected_rescued
    assert sum(r['nonmonotonic'] for r in failed) == expected_nonmonotonic
    output.mkdir(parents=True, exist_ok=False)
    for name, records in [('scenario_opportunities.csv', scenario_rows), ('identification_timing.csv', timing_rows), ('delay_timing_summary.csv', delay_rows), ('identification_checks.csv', horizon_rows)]:
        write_csv(output/name, records)
    failed = [r for r in scenario_rows if not r['prior_success']]
    rescued = sum(bool(r['rescue_delays']) for r in failed)
    print('\nT12e IDENTIFICATION TIMING SUMMARY')
    print('Scenarios:', N)
    print('Prior failures:', len(failed))
    print('Prior failures rescued at any tested delay:', rescued)
    print('Prior failures with no observed rescue:', len(failed)-rescued)
    print('Prior failures with later success after earlier failure:', sum(r['nonmonotonic'] for r in failed))
    for m in METHODS:
        c = confirmations[m]
        subset = [r for r in timing_rows if r['method']==m and not r['prior_success'] and r['ever_rescued']]
        print('\nMethod:', m)
        print('Confirmed across all scenarios:', int((c>=0).sum()), '/', N)
        print('Confirmed among prior failures:', int(((c>=0)&~prior).sum()), '/', int((~prior).sum()))
        print('Confirmed among ever-rescued prior failures:', sum(r['confirmation_step'] != '' for r in subset), '/', rescued)
        print('Confirmed by at least one tested rescue switch:', sum(r['compatible_rescue'] for r in subset), '/', rescued)
        print('Median confirmation seconds (confirmed only):', float(np.median(c[c>=0])*dt) if (c>=0).any() else 'NA')
        for r in delay_rows:
            if r['method']==m:
                print(f"  Delay {r['seconds']:5.1f}s: confirmed active={r['confirmed_active']}/{r['active']}, rescue overlap={r['rescued_confirmed_by_switch']}/{r['rescued']}")
    print('\nOutput:', output)
    print('T12e IDENTIFICATION TIMING PASSED')


def report():
    """Read completed timing outputs, preserving each seed as its own group."""
    print('\nT12e MULTI-SEED IDENTIFICATION TIMING SUMMARY')
    print('seed,method,scenarios,prior_failures,ever_oracle_rescued,confirmed_all,'
          'confirmed_prior_failures,confirmed_ever_rescued,compatible_rescue,median_confirmed_seconds')
    totals = 0
    for seed in SEEDS:
        directory = ROOT / 'T11c_identification_timing' if seed == 42 else OUTPUT / f'seed_{seed}'
        file = directory / 'identification_timing.csv'
        with file.open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 256
        assert len({(r['scenario'], r['method']) for r in rows}) == 256
        assert {r['method'] for r in rows} == set(METHODS)
        for method in METHODS:
            group = [r for r in rows if r['method'] == method]
            assert len(group) == 128
            failed = [r for r in group if not int(r['prior_success'])]
            rescued = [r for r in failed if int(r['ever_rescued'])]
            assert len(failed) == 128 - EXPECTED[seed][0]
            assert len(rescued) == EXPECTED[seed][2]
            confirmed = [float(r['confirmation_seconds']) for r in group if r['confirmation_step'] != '']
            compatible = sum(int(r['compatible_rescue']) for r in rescued)
            assert all(not int(r['compatible_rescue']) or (int(r['ever_rescued']) and r['confirmation_step'] != '') for r in group)
            print(','.join(map(str, (seed, method, len(group), len(failed), len(rescued), len(confirmed),
                  sum(r['confirmation_step'] != '' for r in failed),
                  sum(r['confirmation_step'] != '' for r in rescued), compatible,
                  float(np.median(confirmed)) if confirmed else 'NA'))))
            totals += len(group)
    assert totals == 768
    print('Timing records:', totals)
    print('T12e MULTI-SEED IDENTIFICATION TIMING PASSED')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, choices=(43, 44), default=[43, 44])
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    assert len(set(args.seeds)) == len(args.seeds)
    if not args.report_only:
        paths = {seed: multi.checkpoints(seed) for seed in SEEDS}
        multi.verify_training(paths)
        for seed in args.seeds:
            print(f'\nAnalyzing seed {seed}', flush=True)
            analyze(seed, ORACLE / f'seed_{seed}', OUTPUT / f'seed_{seed}',
                    paths[seed]['gru'].parent / 'training_config.json')
    if all((OUTPUT / f'seed_{seed}/identification_timing.csv').is_file() for seed in (43, 44)):
        report()
    else:
        print('Both seed 43 and seed 44 outputs are required for the combined summary.')


if __name__ == '__main__':
    main()
