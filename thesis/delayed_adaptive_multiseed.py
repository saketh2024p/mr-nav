"""T12f: reproduce T11d fixed-delay adaptive recovery for PPO seeds 43 and 44.
Uses the validated T11d simulation loop unchanged. No training or test-set access.
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from thesis import delayed_adaptive as adaptive
from thesis import delayed_oracle as replay
from thesis import delayed_oracle_multiseed as oracle_multi
from thesis import evaluate_multiseed as multi

ROOT = multi.ROOT
OUTPUT = ROOT / 'T12f_multiseed_adaptive'
TIMING = ROOT / 'T12e_multiseed_timing'
SEEDS = (42, 43, 44)
METHODS = adaptive.METHODS
DELAYS = adaptive.DELAYS
N = replay.N
# (prior, classical, GRU, oracle) randomized-condition endpoint successes.
EXPECTED = {42: (114, 112, 109, 115), 43: (119, 110, 112, 116),
            44: (118, 115, 101, 108)}


def summarize(rows, seed):
    """Derive summaries from episode-level records, not hard-coded totals."""
    assert len(rows) == N * len(METHODS) * len(DELAYS)
    cases = adaptive.index_rows(rows, ('method', 'delay_steps', 'scenario'))
    ids = {r['scenario'] for r in rows}
    assert len(ids) == N
    # Normalize CSV strings and live Python values to the same key types.
    cases = {(m, int(d), s): r for (m, d, s), r in cases.items()}
    assert set(cases) == {(m,d,s) for m in METHODS for d in DELAYS for s in ids}
    flag = multi.flag
    prior = {s: flag(cases[METHODS[0],0,s]['prior_success']) for s in ids}
    assert sum(prior.values()) == EXPECTED[seed][0]
    delays, scenarios = [], []
    for m in METHODS:
        ever, both, confirmed, oracle_ever = set(), set(), set(), set()
        for d in DELAYS:
            group = [cases[m,d,s] for s in sorted(ids)]
            for r in group:
                s = r['scenario']
                b, success, oracle_success = prior[s], flag(r['success']), flag(r['oracle_success'])
                assert flag(r['prior_success']) == b
                assert flag(r['oracle_rescued']) == int(not b and oracle_success)
                assert flag(r['rescued']) == int(not b and success)
                assert flag(r['harmed']) == int(b and not success)
                assert flag(r['oracle_success']) == flag(cases[METHODS[0],d,s]['oracle_success'])
                assert flag(r['switched']) == flag(cases[METHODS[0],d,s]['switched'])
                assert r['geometry'] == cases[METHODS[0],0,s]['geometry']
                if not flag(r['switched']):
                    assert success == oracle_success == b
                    assert not flag(r['confirmed_by_switch'])
                if flag(r['rescued']):
                    ever.add(s)
                    assert flag(r['switched'])
                    if flag(r['oracle_rescued']): both.add(s)
                    if flag(r['confirmed_by_switch']): confirmed.add(s)
                if flag(r['oracle_rescued']): oracle_ever.add(s)
            wins = sum(flag(r['rescued']) for r in group)
            losses = sum(flag(r['harmed']) for r in group)
            success = sum(flag(r['success']) for r in group)
            assert success == sum(prior.values()) + wins - losses
            if d == 0:
                assert success == EXPECTED[seed][1 if m == 'classical' else 2]
                assert sum(flag(r['oracle_success']) for r in group) == EXPECTED[seed][3]
                assert not any(flag(r['confirmed_by_switch']) for r in group)
            delays.append(dict(seed=seed, method=m, delay_steps=d, episodes=N,
                switched=sum(flag(r['switched']) for r in group), successes=success,
                success_pct=100*success/N, rescued=wins, harmed=losses,
                oracle_rescued=sum(flag(r['oracle_rescued']) for r in group),
                both_rescued=sum(flag(r['oracle_rescued']) and flag(r['rescued']) for r in group),
                adaptive_rescued_confirmed=sum(flag(r['rescued']) and flag(r['confirmed_by_switch']) for r in group),
                mean_steps=sum(int(float(r['steps'])) for r in group)/N))
        assert len(oracle_ever) == {42:7,43:1,44:4}[seed]
        scenarios.append(dict(seed=seed, method=m, prior_failures=N-sum(prior.values()),
            ever_adaptive_rescued=len(ever), ever_oracle_rescued=len(oracle_ever),
            same_delay_both_rescued=len(both), ever_adaptive_rescued_confirmed=len(confirmed)))
    return delays, scenarios


def run_seed(seed, paths):
    dest = OUTPUT / f'seed_{seed}'
    if dest.exists():
        raise FileExistsError(f'{dest} already exists; preserve it before rerunning.')
    source = multi.OUTPUT / f'seed_{seed}/policy_evaluation.csv'
    oracle_dir = oracle_multi.OUTPUT / f'seed_{seed}'
    timing_dir = TIMING / f'seed_{seed}'
    # Existing simulation functions look up these globals at runtime.
    # Rebind only for this seed, then restore even if a validation fails.
    saved = replay.SOURCE, replay.CHECKPOINTS, replay.HASHES, adaptive.PATHS, adaptive.HASHES
    try:
        replay.SOURCE = source
        replay.CHECKPOINTS = {m: paths[m] for m in ('prior','oracle')}
        replay.HASHES = {m: multi.metadata(p,'training_summary.json')['final_model_hash']
                         for m,p in replay.CHECKPOINTS.items()}
        adaptive.PATHS = {m: paths[m] for m in METHODS}
        adaptive.HASHES = {m: multi.metadata(p,'training_summary.json')['final_model_hash']
                           for m,p in adaptive.PATHS.items()}
        refs = replay.load_reference()
        original = adaptive.index_rows([r for r in adaptive.read_rows(source)
                                        if r['condition']=='randomized'], ('policy','scenario'))
        oracle = adaptive.index_rows(adaptive.read_rows(oracle_dir/'interventions.csv'), ('scenario','delay_steps'))
        timing = adaptive.index_rows(adaptive.read_rows(timing_dir/'identification_timing.csv'), ('scenario','method'))
        all_rows, max_error = [], 0.0
        with tempfile.TemporaryDirectory() as tmp:
            prior_rows, trace, scenarios, theta, err = replay.run(None, refs, Path(tmp))
            max_error = max(max_error,err)
            order = [r['scenario'] for r in scenarios]
            with np.load(oracle_dir/'prior_measurements.npz', allow_pickle=False) as z:
                assert z['scenario'].astype(str).tolist() == order
                assert z['geometry'].astype(str).tolist() == [r['geometry'] for r in scenarios]
                assert np.array_equal(z['true_parameters'],theta)
                assert np.isclose(float(z['dt']),.1)
                for key in ('angle','velocity','valid','done'):
                    assert np.allclose(torch.stack([f[key] for f in trace]).numpy(),z[key],atol=1e-6,rtol=0),key
            baseline = {r['scenario']:r for r in prior_rows}
            assert len(baseline)==N and sum(r['success'] for r in prior_rows)==EXPECTED[seed][0]
            assert set(oracle)=={(s,d) for s in order for d in ('never',*map(str,DELAYS))}
            assert set(timing)=={(s,m) for s in order for m in METHODS}
            for s,b in baseline.items(): adaptive.verify_outcome(b,oracle[s,'never'])
            print(f'Seed {seed}: prior endpoint and saved measurements PASSED',flush=True)
            for m in METHODS:
                for d in DELAYS:
                    rows,err=adaptive.run(m,d,refs,trace,order,theta,Path(tmp))
                    max_error=max(max_error,err)
                    for r in rows:
                        s=r['scenario']; b=baseline[s]; o=oracle[s,str(d)]; t=timing[s,m]
                        assert r['geometry']==b['geometry']==o['geometry']
                        assert r['switched']==int(b['steps']>d)==int(o['switched'])
                        assert int(t['prior_success'])==b['success']
                        assert int(t['prior_terminal_step'])==b['steps']
                        if not r['switched']: adaptive.verify_outcome(r,b)
                        if d==0: adaptive.verify_outcome(r,original[m,s])
                        confirmed=bool(t['confirmation_step']) and int(t['confirmation_step'])<=d and bool(r['switched'])
                        r.update(prior_success=b['success'],oracle_success=int(o['success']),
                                 confirmed_by_switch=int(confirmed),rescued=int(not b['success'] and r['success']),
                                 harmed=int(b['success'] and not r['success']),
                                 oracle_rescued=int(not b['success'] and int(o['success'])))
                    all_rows.extend(rows)
                    print(f"Seed {seed}, {m}, delay {d}: success={sum(r['success'] for r in rows)}/{N}, "
                          f"rescued={sum(r['rescued'] for r in rows)}, harmed={sum(r['harmed'] for r in rows)}",flush=True)
        delays,scenario_summary=summarize(all_rows,seed)
        dest.mkdir(parents=True,exist_ok=False)
        for name,records in [('adaptive_interventions.csv',all_rows),('adaptive_delay_summary.csv',delays),
                             ('adaptive_scenario_summary.csv',scenario_summary)]:
            oracle_multi.write_csv(dest/name,records)
        print(f'Seed {seed}: endpoint, prefix, estimator counts, frozen models and normalizers PASSED; maximum velocity error={max_error}',flush=True)
    finally:
        replay.SOURCE,replay.CHECKPOINTS,replay.HASHES,adaptive.PATHS,adaptive.HASHES=saved


def report():
    all_delays, all_scenarios=[],[]
    for seed in SEEDS:
        directory=adaptive.OUTPUT if seed==42 else OUTPUT/f'seed_{seed}'
        path=directory/'adaptive_interventions.csv'
        if not path.is_file():
            print(f'Seed {seed} results missing; combined report not complete.')
            return
        delays,scenarios=summarize(adaptive.read_rows(path),seed)
        all_delays.extend(delays); all_scenarios.extend(scenarios)
    assert len(all_delays)==42 and len(all_scenarios)==6
    print('\nT12f MULTI-SEED ADAPTIVE RECOVERY SUMMARY')
    for name,records in [('combined_scenario_summary.csv',all_scenarios),('combined_delay_summary.csv',all_delays)]:
        print(','.join(records[0]))
        for r in records: print(','.join(map(str,r.values())))
        path=OUTPUT/name
        if path.exists():
            old=adaptive.read_rows(path)
            assert old==[{k:str(v) for k,v in r.items()} for r in records],path
        else: oracle_multi.write_csv(path,records)
        print()
    print('Available adaptive intervention outcomes:',len(all_delays)*N)
    print('T12f MULTI-SEED ADAPTIVE RECOVERY PASSED')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,choices=(43,44),default=[43,44])
    args=parser.parse_args()
    assert len(set(args.seeds))==len(args.seeds)
    torch.set_num_threads(2)
    paths={s:multi.checkpoints(s) for s in SEEDS}
    multi.verify_training(paths)
    signature,counts=multi.read_results(multi.REFERENCE)
    assert counts==multi.EXPECTED_42
    for seed in (43,44):
        sig,counts=multi.read_results(multi.OUTPUT/f'seed_{seed}/policy_evaluation.csv')
        assert sig==signature
        c=counts['randomized']
        assert (c[5],c[2],c[3],c[4])==EXPECTED[seed]
    for seed in args.seeds: run_seed(seed,paths[seed])
    report()


if __name__=='__main__':
    main()
