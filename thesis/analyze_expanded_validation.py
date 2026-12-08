"""T13e: verify and analyze all expanded validation CSVs; no simulator rollouts.
Run from mr-nav: python -m thesis.analyze_expanded_validation
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
POLICIES = ('nominal', 'randomized', 'classical', 'gru', 'oracle', 'prior')
CONDITIONS = ('nominal', 'randomized')
FLAGS = ('success', 'collision', 'out_of_bounds', 'timeout')
CONTRASTS = (('randomized','nominal'), ('classical','randomized'),
             ('gru','classical'), ('classical','prior'), ('gru','prior'),
             ('oracle','prior'), ('oracle','classical'))
BINS = ('margin_le_0.5', 'margin_0.5_to_1', 'margin_gt_1')
OUTPUT = Path('thesis/results/T13e_expanded_analysis')
BOOTSTRAPS = 10000


def flag(x):
    x = str(x).strip().lower()
    if x in ('1', '1.0', 'true'):
        return 1
    if x in ('0', '0.0', 'false'):
        return 0
    raise ValueError(x)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(batch_module, multi):
    batches = batch_module.plan_batches()
    root = batch_module.OUTPUT
    plan = json.loads((root / 'batch_plan.json').read_text())
    assert plan == {'manifest_sha256': batch_module.MANIFEST_HASH,
                    'batch_size': 128, 'batch_seed_offset': 10000,
                    'batches': batches}, 'Batch plan changed'
    paths = {s: multi.checkpoints(s) for s in SEEDS}
    multi.verify_training(paths)
    expected = {root / f'seed_{s}/batch_{b:02d}/policy_evaluation.csv'
                for s in SEEDS for b in range(16)}
    assert set(root.rglob('policy_evaluation.csv')) == expected, 'Unexpected or missing CSVs'
    all_names = [g for names in batches for g in names]
    assert len(all_names) == len(set(all_names)) == 1974
    groups, hashes = {}, {}
    for b, names in enumerate(batches):
        sig_ref = None
        for s in SEEDS:
            path = root / f'seed_{s}/batch_{b:02d}/policy_evaluation.csv'
            rows, sig = batch_module.validate_results(path, names)
            if sig_ref is None:
                sig_ref = sig
            assert sig == sig_ref, (s,b,'scenario mismatch')
            if b == 0:
                batch_module.verify_pilot(rows, s)
            for r in rows:
                key = (s,r['condition'],r['geometry'],r['policy'])
                assert key not in groups, key
                assert Path(r['checkpoint']).resolve() == paths[s][r['policy']].resolve(), (key,'checkpoint path mismatch')
                assert all(math.isfinite(float(r[f])) for f in ('start_x','start_y','target_x','target_y','true_k','true_ux','true_uy','steps','reward'))
                step = float(r['steps'])
                assert step.is_integer() and 1 <= step <= 1501, (key,step)
                assert any(flag(r[f]) for f in FLAGS), (key,'no terminal flag')
                k, ux, uy = (float(r[f]) for f in ('true_k','true_ux','true_uy'))
                if r['condition'] == 'nominal':
                    assert (k,ux,uy) == (1.,0.,0.), key
                else:
                    assert .5 <= k <= 1.5 and -1 <= ux <= 1 and -1 <= uy <= 1, key
                groups[key] = r
            hashes[str(path)] = sha(path)
        print(f'Batch {b:02d}: {len(names)} geometries, all three seeds matched PASSED', flush=True)
    assert len(groups) == 71064
    return groups, batches, hashes


def paired(a,b):
    w = int(np.sum((a==1)&(b==0)))
    l = int(np.sum((a==0)&(b==1)))
    both = int(np.sum((a==1)&(b==1)))
    n = len(a)
    d = w+l
    p = min(1., 2*sum(math.comb(d,i) for i in range(min(w,l)+1))/2**d)
    assert int(a.sum()) == w+both and int(b.sum()) == l+both
    return dict(n=n,wins=w,losses=l,both_success=both,neither_success=n-w-l-both,
                difference_pp=100*(w-l)/n,exact_mcnemar_p=p)


def bootstrap(case_delta, draws=BOOTSTRAPS, seed=2040):
    """One resampled geometry index vector shared across every contrast and fixed seed."""
    n, m = case_delta.shape
    rng = np.random.default_rng(seed)
    result = np.empty((draws,m))
    for start in range(0,draws,128):
        stop = min(draws,start+128)
        idx = rng.integers(0,n,size=(stop-start,n))
        result[start:stop] = case_delta[idx].mean(axis=1)
    return np.percentile(result,[2.5,97.5],axis=0)


def analyze(groups,batches,draws=BOOTSTRAPS):
    names = [g for b in batches for g in b]
    subsets = {'pilot':batches[0], 'new_only':names[len(batches[0]):], 'full':names}
    tables = {n:[] for n in ('performance_by_seed','performance_across_seeds','paired_by_seed','paired_across_seeds','authority_strata')}
    for subset, ids in subsets.items():
        n = len(ids)
        for c in CONDITIONS:
            # Geometry is the key; local scenario indices repeat across batches.
            scores = {(s,p):np.array([flag(groups[s,c,g,p]['success']) for g in ids],dtype=np.int8)
                      for s in SEEDS for p in POLICIES}
            for p in POLICIES:
                recs = []
                for s in SEEDS:
                    rows = [groups[s,c,g,p] for g in ids]
                    rec = dict(subset=subset,condition=c,policy=p,seed=s,geometries=n)
                    for f in FLAGS:
                        count = sum(flag(r[f]) for r in rows)
                        rec[f+'_count'] = count
                        rec[f+'_pct'] = 100*count/n
                    rec['mean_steps'] = float(np.mean([float(r['steps']) for r in rows]))
                    rec['mean_reward'] = float(np.mean([float(r['reward']) for r in rows]))
                    tables['performance_by_seed'].append(rec)
                    recs.append(rec)
                rates = [r['success_pct'] for r in recs]
                agg = dict(subset=subset,condition=c,policy=p,geometries=n,training_seeds=len(SEEDS),
                           seed_42_pct=rates[0],seed_43_pct=rates[1],seed_44_pct=rates[2],
                           seed_sd_pp=float(np.std(rates,ddof=1)))
                for f in FLAGS:
                    agg['mean_'+f+'_pct'] = float(np.mean([r[f+'_pct'] for r in recs]))
                for f in ('mean_steps','mean_reward'):
                    agg[f] = float(np.mean([r[f] for r in recs]))
                tables['performance_across_seeds'].append(agg)
            case_deltas = []
            all_deltas = []
            for a,b in CONTRASTS:
                deltas = []
                for s in SEEDS:
                    rec = paired(scores[s,a],scores[s,b])
                    tables['paired_by_seed'].append(dict(subset=subset,condition=c,seed=s,policy=a,reference=b,**rec))
                    deltas.append(rec['difference_pp'])
                cases = 100*np.stack([scores[s,a]-scores[s,b] for s in SEEDS]).mean(axis=0)
                assert math.isclose(float(cases.mean()),float(np.mean(deltas)),abs_tol=1e-10)
                case_deltas.append(cases)
                all_deltas.append(deltas)
            intervals = bootstrap(np.stack(case_deltas,axis=1),draws=draws)
            for i,(a,b) in enumerate(CONTRASTS):
                d = all_deltas[i]
                tables['paired_across_seeds'].append(dict(subset=subset,condition=c,policy=a,reference=b,
                    geometries=n,training_seeds=len(SEEDS),mean_difference_pp=float(np.mean(d)),seed_sd_pp=float(np.std(d,ddof=1)),
                    positive_seeds=sum(x>0 for x in d),tied_seeds=sum(x==0 for x in d),negative_seeds=sum(x<0 for x in d),
                    scenario_bootstrap_low_pp=float(intervals[0,i]),scenario_bootstrap_high_pp=float(intervals[1,i])))
            if c == 'randomized':
                margin = np.array([2*float(groups[42,c,g,'prior']['true_k'])-math.hypot(float(groups[42,c,g,'prior']['true_ux']),float(groups[42,c,g,'prior']['true_uy'])) for g in ids])
                masks = (margin<=.5,(margin>.5)&(margin<=1),margin>1)
                assert sum(int(m.sum()) for m in masks)==n
                for label,mask in zip(BINS,masks):
                    count = int(mask.sum())
                    for p in POLICIES:
                        successes = [int(scores[s,p][mask].sum()) for s in SEEDS]
                        tables['authority_strata'].append(dict(subset=subset,stratum=label,policy=p,geometries=count,
                            seed_42_successes=successes[0],seed_43_successes=successes[1],seed_44_successes=successes[2],
                            mean_success_pct=100*sum(successes)/(count*len(SEEDS)) if count else None))
        print(f'Analyzed {subset}: {n} geometries',flush=True)
    return tables


def main():
    from thesis import evaluate_validation_batches as batch_module
    from thesis import evaluate_multiseed as multi
    if OUTPUT.exists():
        raise FileExistsError(f'{OUTPUT} exists; preserve previous analysis before rerunning')
    groups,batches,hashes = load_inputs(batch_module,multi)
    tables = analyze(groups,batches)
    expected = {'performance_by_seed':108,'performance_across_seeds':36,'paired_by_seed':126,'paired_across_seeds':42,'authority_strata':54}
    assert {k:len(v) for k,v in tables.items()} == expected
    OUTPUT.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        with (OUTPUT/f'{name}.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUTPUT/'analysis_manifest.json').write_text(json.dumps(dict(input_sha256=hashes,bootstrap_draws=BOOTSTRAPS,
        bootstrap_rng_seed=2040,bootstrap_unit='geometry, fixed three training seeds',
        manifest_sha256=batch_module.MANIFEST_HASH,source_outcomes=len(groups),
        flags='raw, may overlap',intervals='exploratory, unadjusted'),indent=2))
    print('\nT13e EXPANDED VALIDATION ANALYSIS SUMMARY')
    for subset in ('pilot','new_only','full'):
        for c in CONDITIONS:
            print(f'\n{subset}, {c}: mean success % (seed SD pp)')
            for r in tables['performance_across_seeds']:
                if r['subset']==subset and r['condition']==c:
                    print(f"{r['policy']:10s}: {r['mean_success_pct']:.2f}% (SD {r['seed_sd_pp']:.2f})")
        print(f'\n{subset}, randomized paired contrasts:')
        for r in tables['paired_across_seeds']:
            if r['subset']==subset and r['condition']=='randomized':
                print(f"{r['policy']:10s} vs {r['reference']:10s}: delta={r['mean_difference_pp']:+.2f} pp, scenario-only 95% interval=[{r['scenario_bootstrap_low_pp']:+.2f}, {r['scenario_bootstrap_high_pp']:+.2f}], positive/tied/negative seeds={r['positive_seeds']}/{r['tied_seeds']}/{r['negative_seeds']}")
    print('\nVerified files:',len(hashes))
    print('Verified outcomes:',len(groups))
    print('Verified validation geometries:',sum(map(len,batches)))
    print('New-only geometries:',sum(map(len,batches[1:])))
    print('Per-seed contrasts:',len(tables['paired_by_seed']))
    print('Across-seed contrasts:',len(tables['paired_across_seeds']))
    print('Authority stratum records:',len(tables['authority_strata']))
    print('Intervals conditional on three fixed PPO seeds; exploratory and unadjusted.')
    print('Output:',OUTPUT)
    print('T13e EXPANDED VALIDATION ANALYSIS PASSED')


if __name__=='__main__':
    main()
