"""T12c: paired validation analysis; no simulator or training is invoked."""
import csv
import math
import random
from pathlib import Path
from statistics import mean, stdev

from thesis.evaluate_multiseed import (
    REFERENCE, OUTPUT as EVAL_OUTPUT, POLICIES, CONDITIONS, flag, read_results,
)

OUTPUT = Path('thesis/results/T12c_multiseed_analysis')
SEEDS = (42, 43, 44)
EXPECTED = {
    42: {'nominal': (117,121,117,119,121,123), 'randomized': (109,112,112,109,115,114)},
    43: {'nominal': (123,123,116,120,119,124), 'randomized': (114,113,110,112,116,119)},
    44: {'nominal': (122,125,121,110,113,126), 'randomized': (113,118,115,101,108,118)},
}
COMPARISONS = (('randomized','nominal'), ('classical','randomized'),
               ('gru','classical'), ('classical','prior'), ('gru','prior'),
               ('oracle','prior'), ('oracle','classical'))
BINS = ('margin_le_0.5', 'margin_0.5_to_1', 'margin_gt_1')
BOOTSTRAPS = 10000


def paired(a, b):
    assert len(a) == len(b) and len(a) > 0
    w = sum(x == 1 and y == 0 for x, y in zip(a,b))
    l = sum(x == 0 and y == 1 for x, y in zip(a,b))
    both = sum(x == y == 1 for x,y in zip(a,b))
    neither = len(a)-w-l-both
    d = w+l
    p = min(1.0, 2*sum(math.comb(d,i) for i in range(min(w,l)+1))/2**d)
    assert sum(a) == both+w and sum(b) == both+l
    return dict(n=len(a), wins=w, losses=l, both_success=both,
                neither_success=neither, difference_pp=100*(w-l)/len(a), exact_mcnemar_p=p)


def percentile(values, q):
    ordered = sorted(values)
    pos = (len(ordered)-1)*q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (pos-lo)*(ordered[hi]-ordered[lo])


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    groups, reference = {}, None
    for s in SEEDS:
        path = REFERENCE if s == 42 else EVAL_OUTPUT / f'seed_{s}/policy_evaluation.csv'
        sig, counts = read_results(path)
        assert counts == EXPECTED[s], (s, counts)
        if reference is None:
            reference = sig
        assert sig == reference, s
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                key = (s,row['condition'],row['scenario'],row['policy'])
                assert key not in groups, key
                groups[key] = row
    assert len(groups) == 4608
    per_seed, aggregate, performance, strata = [], [], [], []
    for c in CONDITIONS:
        ids = sorted(i for condition,i in reference if condition == c)
        assert len(ids) == 128
        scores = {(s,p): [flag(groups[s,c,i,p]['success']) for i in ids]
                  for s in SEEDS for p in POLICIES}
        for p in POLICIES:
            rates = [100*mean(scores[s,p]) for s in SEEDS]
            performance.append(dict(condition=c,policy=p,seed_42_pct=rates[0],
                                    seed_43_pct=rates[1],seed_44_pct=rates[2],
                                    mean_pct=mean(rates),seed_sd_pp=stdev(rates)))
        # The same resampled scenario indices are used for every policy/seed contrast.
        rng = random.Random(2040)
        indices = [rng.choices(range(len(ids)),k=len(ids)) for _ in range(BOOTSTRAPS)]
        for a,b in COMPARISONS:
            deltas = []
            for s in SEEDS:
                record = paired(scores[s,a],scores[s,b])
                per_seed.append(dict(condition=c,seed=s,policy=a,reference=b,**record))
                deltas.append(record['difference_pp'])
            # Average across the three fixed trained-policy pairs per scenario.
            case_delta = [100*mean(scores[s,a][i]-scores[s,b][i] for s in SEEDS)
                          for i in range(len(ids))]
            assert math.isclose(mean(case_delta),mean(deltas),abs_tol=1e-10)
            boot = [mean(case_delta[i] for i in sample) for sample in indices]
            aggregate.append(dict(condition=c,policy=a,reference=b,unique_scenarios=len(ids),
                                  training_seeds=len(SEEDS),mean_difference_pp=mean(deltas),
                                  seed_sd_pp=stdev(deltas),positive_seeds=sum(d>0 for d in deltas),
                                  tied_seeds=sum(d==0 for d in deltas),negative_seeds=sum(d<0 for d in deltas),
                                  scenario_bootstrap_low_pp=percentile(boot,.025),
                                  scenario_bootstrap_high_pp=percentile(boot,.975)))
        if c == 'randomized':
            bins = {b: [] for b in BINS}
            for i,case in enumerate(ids):
                row = groups[42,c,case,'prior']
                m = 2*float(row['true_k'])-math.hypot(float(row['true_ux']),float(row['true_uy']))
                assert math.isfinite(m)
                label = BINS[0] if m<=.5 else BINS[1] if m<=1 else BINS[2]
                bins[label].append(i)
            for label, subset in bins.items():
                for p in POLICIES:
                    counts = [sum(scores[s,p][i] for i in subset) for s in SEEDS]
                    strata.append(dict(stratum=label,policy=p,unique_scenarios=len(subset),
                                       seed_42_successes=counts[0],seed_43_successes=counts[1],
                                       seed_44_successes=counts[2],mean_pct=100*mean(counts)/len(subset) if subset else None))
    OUTPUT.mkdir(parents=True,exist_ok=False)
    for name,rows in [('performance.csv',performance),('paired_by_seed.csv',per_seed),
                      ('paired_across_seeds.csv',aggregate),('authority_strata.csv',strata)]:
        with (OUTPUT/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert len(per_seed)==42 and len(aggregate)==14 and len(strata)==18
    print('\nT12c MULTI-SEED PAIRED ANALYSIS SUMMARY')
    for row in aggregate:
        if row['condition']=='randomized':
            print(f"{row['policy']:10s} vs {row['reference']:10s}: "
                  f"delta={row['mean_difference_pp']:+.2f} pp, "
                  f"scenario-only 95% interval=[{row['scenario_bootstrap_low_pp']:+.2f}, "
                  f"{row['scenario_bootstrap_high_pp']:+.2f}], "
                  f"positive/tied/negative seeds={row['positive_seeds']}/"
                  f"{row['tied_seeds']}/{row['negative_seeds']}")
    print('Verified outcomes:',len(groups))
    print('Per-seed contrasts:',len(per_seed))
    print('Across-seed contrasts:',len(aggregate))
    print('Authority stratum records:',len(strata))
    print('Intervals conditional on three fixed training seeds; exploratory, unadjusted.')
    print('Output:',OUTPUT)
    print('T12c MULTI-SEED PAIRED ANALYSIS PASSED')


if __name__=='__main__':
    main()
