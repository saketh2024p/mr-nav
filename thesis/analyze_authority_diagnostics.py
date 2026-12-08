"""T13g: exploratory paired authority diagnostics; no simulation or training."""
import csv
import json
import math
from pathlib import Path
import numpy as np

SEEDS = (42, 43, 44)
POLICIES = ('nominal', 'randomized', 'classical', 'gru', 'oracle', 'prior')
CONTRASTS = tuple((p, b) for p in ('classical','gru','oracle') for b in ('randomized','prior')) + (('prior','randomized'),)
LABELS = ('low','moderate','high')
DRAWS = 10000
OUTPUT = Path('thesis/results/T13g_authority_diagnostics')


def resample(cases, rng, draws):
    n, m = cases.shape
    assert n > 0
    out = np.empty((draws, m))
    for start in range(0, draws, 128):
        stop = min(draws, start+128)
        idx = rng.integers(0, n, size=(stop-start,n))
        out[start:stop] = cases[idx].mean(axis=1)
    return out


def analyze(groups, ids, flag, draws=DRAWS):
    condition = 'randomized'
    n = len(ids)
    assert len(set(ids)) == n
    margins = np.array([2*float(groups[42,condition,g,'prior']['true_k']) - math.hypot(float(groups[42,condition,g,'prior']['true_ux']),float(groups[42,condition,g,'prior']['true_uy'])) for g in ids])
    masks = (margins<=.5, (margins>.5)&(margins<=1), margins>1)
    assert sum(int(m.sum()) for m in masks) == n
    scores = {p:np.array([[flag(groups[s,condition,g,p]['success']) for g in ids] for s in SEEDS],dtype=np.int8) for p in POLICIES}
    steps = {p:np.array([[float(groups[s,condition,g,p]['steps']) for g in ids] for s in SEEDS]) for p in POLICIES}
    delta = np.stack([scores[a]-scores[b] for a,b in CONTRASTS],axis=-1)
    assert delta.shape == (3,n,len(CONTRASTS))
    cases = 100*delta.mean(axis=0)
    rng = np.random.default_rng(2041)
    samples = {}
    paired, duration, interaction = [], [], []
    for label,mask in zip(LABELS,masks):
        count = int(mask.sum())
        samples[label] = resample(cases[mask],rng,draws)
        bounds = np.percentile(samples[label],[2.5,97.5],axis=0)
        for j,(a,b) in enumerate(CONTRASTS):
            d = delta[:,mask,j]
            seed_d = 100*d.mean(axis=1)
            wins, losses = int((d==1).sum()), int((d==-1).sum())
            effect = float(seed_d.mean())
            assert math.isclose(effect,100*(wins-losses)/(3*count),abs_tol=1e-10)
            paired.append(dict(stratum=label,geometries=count,policy=a,reference=b,wins=wins,losses=losses,delta_pp=effect,seed_42_pp=seed_d[0],seed_43_pp=seed_d[1],seed_44_pp=seed_d[2],low95_pp=bounds[0,j],high95_pp=bounds[1,j]))
        for p in POLICIES:
            win = scores[p][:,mask].astype(bool)
            durations = steps[p][:,mask]*.1
            success = durations[win]
            duration.append(dict(stratum=label,policy=p,geometries=count,successful_instances=len(success),mean_success_seconds=float(success.mean()) if len(success) else '',median_success_seconds=float(np.median(success)) if len(success) else ''))
    # Difference in relative policy effect across strata, not a causal effect of margin.
    low, high = masks[0], masks[2]
    intervals = np.percentile(samples['low']-samples['high'],[2.5,97.5],axis=0)
    for j,(a,b) in enumerate(CONTRASTS):
        diff = cases[low,j].mean()-cases[high,j].mean()
        interaction.append(dict(policy=a,reference=b,low_geometries=int(low.sum()),high_geometries=int(high.sum()),low_minus_high_pp=float(diff),low95_pp=intervals[0,j],high95_pp=intervals[1,j]))
    return paired,duration,interaction


def main():
    from thesis import analyze_expanded_validation as base
    from thesis import evaluate_validation_batches as batch_module
    from thesis import evaluate_multiseed as multi
    if OUTPUT.exists():
        raise FileExistsError(f'{OUTPUT} already exists; preserve it before rerunning')
    groups,batches,hashes = base.load_inputs(batch_module,multi)
    prior_manifest = json.loads((base.OUTPUT/'analysis_manifest.json').read_text())
    assert hashes == prior_manifest['input_sha256'], 'Expanded evaluation CSVs changed since T13e'
    ids = [g for batch in batches[1:] for g in batch]
    assert len(ids)==1846
    paired,duration,interaction = analyze(groups,ids,base.flag)
    assert len(paired)==21 and len(duration)==18 and len(interaction)==7
    assert [r['geometries'] for r in paired[::7]] == [229,440,1177]
    OUTPUT.mkdir(parents=True,exist_ok=False)
    for name, rows in [('paired_authority',paired),('successful_episode_duration',duration),('authority_interactions',interaction)]:
        with (OUTPUT/f'{name}.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUTPUT/'analysis_manifest.json').write_text(json.dumps(dict(input_sha256=hashes,bootstrap_draws=DRAWS,bootstrap_seed=2041,subset='new_only',condition='randomized',unit='geometry within strata, fixed PPO seeds',intervals='exploratory and unadjusted',interaction='low minus high relative effect, independently resampled strata'),indent=2))
    print('\nT13g AUTHORITY DIAGNOSTICS SUMMARY')
    for r in paired:
        print(f"{r['stratum']:8s} {r['policy']:9s} vs {r['reference']:10s}: {r['delta_pp']:+.2f} pp [{r['low95_pp']:+.2f}, {r['high95_pp']:+.2f}], seed deltas=({r['seed_42_pp']:+.2f}, {r['seed_43_pp']:+.2f}, {r['seed_44_pp']:+.2f})")
    print('\nLow-minus-high relative effect:')
    for r in interaction:
        print(f"{r['policy']:9s} vs {r['reference']:10s}: {r['low_minus_high_pp']:+.2f} pp [{r['low95_pp']:+.2f}, {r['high95_pp']:+.2f}]")
    print('\nSuccess-only duration (descriptive, different successful subsets):')
    for r in duration:
        print(f"{r['stratum']:8s} {r['policy']:10s}: n={r['successful_instances']}, mean seconds={r['mean_success_seconds']}")
    print('Verified original input hashes:',len(hashes))
    print('Paired authority contrasts:',len(paired))
    print('Authority interactions:',len(interaction))
    print('Success-only duration records:',len(duration))
    print('T13g AUTHORITY DIAGNOSTICS PASSED')


if __name__=='__main__':
    main()
