"""T14a: reproducible local figures from verified T13e/T13g and T12f CSVs.
Run from mr-nav: python -m thesis.plot_thesis_results
No training, simulation or checkpoint changes. Output PNG and SVG.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('thesis/results')
OUTPUT = ROOT / 'T14a_thesis_figures'
POLICIES = ('nominal','randomized','classical','gru','oracle','prior')
NAMES = dict(zip(POLICIES, ('Nominal','Randomized','Classical','GRU','Oracle','Prior')))
STRATA = ('low','moderate','high')
SEEDS = (42,43,44)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def index(rows, *keys):
    result = {tuple(r[k] for k in keys):r for r in rows}
    assert len(result)==len(rows), keys
    return result


def save(fig, name):
    for ext in ('png','svg'):
        fig.savefig(OUTPUT / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def forest(rows, effect, lower, upper, title, name):
    fig, ax = plt.subplots(figsize=(8,4.7))
    y = np.arange(len(rows))
    d,l,h = (np.array([float(r[k]) for r in rows]) for k in (effect,lower,upper))
    assert np.all(l<=h)
    ax.hlines(y,l,h,linewidth=1.5)
    ax.scatter(d,y,zorder=3)
    ax.axvline(0,linestyle='--',linewidth=1)
    ax.set_yticks(y,[f"{NAMES[r['policy']]} vs {NAMES[r['reference']]}" for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel('Success difference (percentage points)')
    ax.set_title(title)
    ax.grid(axis='x',alpha=.2)
    fig.text(.5,.01,'Scenario-only 95% bootstrap intervals; fixed PPO seeds; exploratory, unadjusted.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    save(fig,name)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'{OUTPUT} already exists; preserve it before rerunning')
    exp=ROOT/'T13e_expanded_analysis'
    auth=ROOT/'T13g_authority_diagnostics'
    adapt=ROOT/'T12f_multiseed_adaptive'
    oracle_paths=[ROOT/'T11b_delayed_oracle'/'delay_summary.csv'] + [ROOT/'T12d_multiseed_oracle'/f'seed_{s}'/'delay_summary.csv' for s in SEEDS[1:]]
    paths=[exp/'performance_across_seeds.csv', exp/'paired_across_seeds.csv', exp/'authority_strata.csv', auth/'authority_interactions.csv',auth/'successful_episode_duration.csv',adapt/'combined_delay_summary.csv',*oracle_paths]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    performance,paired,authority,interactions,duration,adaptive,*oracle = [read(p) for p in paths]
    assert list(map(len,(performance,paired,authority,interactions,duration,adaptive))) == [36,42,54,7,18,42]
    p=index(performance,'subset','condition','policy')
    a=index(authority,'subset','stratum','policy')
    dr=index(duration,'stratum','policy')
    ad=index(adaptive,'seed','method','delay_steps')
    od=[index(rows,'delay_steps') for rows in oracle]
    assert all(len(d)==8 for d in od)
    assert all(int(p['new_only','randomized',m]['geometries'])==1846 for m in POLICIES)
    assert sum(int(a['new_only',b,'prior']['geometries']) for b in ('margin_le_0.5','margin_0.5_to_1','margin_gt_1'))==1846
    assert all(int(r['episodes'])==128 for r in adaptive+sum(oracle,[]))
    OUTPUT.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    # 1: New-only success: point mean + each actual seed, not independent episode error bars.
    fig,ax=plt.subplots(figsize=(8,4.8)); x=np.arange(len(POLICIES))
    for i,c in enumerate(('nominal','randomized')):
        rows=[p['new_only',c,m] for m in POLICIES]; pos=x+(-.18 if i==0 else .18)
        bars=ax.bar(pos,[float(r['mean_success_pct']) for r in rows],width=.34,label=c.capitalize(),alpha=.65)
        for j,s in enumerate(SEEDS):
            ax.scatter(pos+(j-1)*.055,[float(r[f'seed_{s}_pct']) for r in rows],color=bars[0].get_facecolor(),edgecolors='black',s=19,zorder=3)
    ax.set_xticks(x,[NAMES[m] for m in POLICIES]);ax.set_ylim(0,105);ax.set_ylabel('Success (%)');ax.set_title('Navigation on 1,846 new validation geometries');ax.legend();ax.grid(axis='y',alpha=.2)
    fig.text(.5,.01,'Bars: mean across three PPO seeds. Dots: individual seed rates.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.05,1,1));save(fig,'01_navigation_success')
    # 2: Paired differences on new geometries.
    rows=[r for r in paired if r['subset']=='new_only' and r['condition']=='randomized'];assert len(rows)==7
    forest(rows,'mean_difference_pp','scenario_bootstrap_low_pp','scenario_bootstrap_high_pp','Paired contrasts on new validation geometries','02_paired_contrasts')
    # 3: Absolute performance over prespecified authority bins.
    bins=('margin_le_0.5','margin_0.5_to_1','margin_gt_1'); counts=[int(a['new_only',b,'prior']['geometries']) for b in bins]
    fig,ax=plt.subplots(figsize=(8,4.8))
    for m in POLICIES:ax.plot(range(3),[float(a['new_only',b,m]['mean_success_pct']) for b in bins],marker='o',label=NAMES[m])
    ax.set_xticks(range(3),[f'{s.capitalize()}\n(n={n})' for s,n in zip(STRATA,counts)]);ax.set_ylabel('Success (%)');ax.set_ylim(0,105);ax.set_title('Success by control-authority stratum');ax.legend(ncol=3,fontsize=9);ax.grid(axis='y',alpha=.2);fig.tight_layout();save(fig,'03_authority_success')
    # 4: Difference of differences, includes constant-prior comparisons.
    forest(interactions,'low_minus_high_pp','low95_pp','high95_pp','Low-minus-high authority interaction','04_authority_interactions')
    # 5: Success-only duration; explicitly not a matched common-success analysis.
    fig,ax=plt.subplots(figsize=(8,4.8))
    for m in POLICIES:ax.plot(range(3),[float(dr[s,m]['mean_success_seconds']) for s in STRATA],marker='o',label=NAMES[m])
    ax.set_xticks(range(3),[s.capitalize() for s in STRATA]);ax.set_ylabel('Mean simulated duration (s)');ax.set_title('Duration conditional on successful navigation');ax.legend(ncol=3,fontsize=9);ax.grid(axis='y',alpha=.2)
    fig.text(.5,.01,'Different successful subsets by controller; descriptive, not a paired speed comparison.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.05,1,1));save(fig,'05_success_duration')
    # 6: Fixed-delay intervention success, original pilot only.
    delays=(0,10,20,50,100,200,500); times=np.array(delays)*.1
    baseline=sum(int(d['never',]['successes']) for d in od)
    assert baseline==351
    fig,ax=plt.subplots(figsize=(8,4.8));ax.axhline(100*baseline/384,linestyle='--',label='Never switch (prior)')
    for m in ('oracle','classical','gru'):
        counts=[]
        for t in delays:
            rows=[d[str(t),] for d in od] if m=='oracle' else [ad[str(s),m,str(t)] for s in SEEDS]
            for r,d in zip(rows,od):assert int(r['successes'])==int(d['never',]['successes'])+int(r['rescued'])-int(r['harmed'])
            counts.append(sum(int(r['successes']) for r in rows))
        ax.plot(times,100*np.array(counts)/384,marker='o',label=NAMES[m])
    ax.set_xlabel('Fixed intervention time (s)');ax.set_ylabel('Success (%)');ax.set_title('Delayed recovery: 128 pilot scenarios × 3 seeds');ax.legend();ax.grid(alpha=.2);fig.tight_layout();save(fig,'06_delayed_recovery')
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (OUTPUT/'figure_manifest.json').write_text(json.dumps({'source_sha256':hashes,'matplotlib_version':matplotlib.__version__,'figures':sorted(p.name for p in OUTPUT.glob('*.svg')),'note':'Pilot recovery and new-only validation are distinct experiments.'},indent=2))
    assert len(list(OUTPUT.glob('*.svg')))==len(list(OUTPUT.glob('*.png')))==6
    print('T14a THESIS FIGURES SUMMARY')
    print('Source CSV files:',len(paths));print('Figures: 6 (6 PNG + 6 SVG)');print('Output:',OUTPUT);print('T14a THESIS FIGURES PASSED')


if __name__=='__main__':
    main()
