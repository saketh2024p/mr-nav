"""T17b: locked classical warm-start checkpoint validation, randomized dynamics.
Reuse T13d validation scenario plan and T17a verified checkpoint evaluator.
Pilot batch 0 is excluded; no test split, no training, no overwrites.
"""
import argparse
import math
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from thesis import evaluate_finetune_checkpoints as traj
from thesis import evaluate_finetune_ppo as ev
from thesis import evaluate_validation_batches as batches_mod
from thesis import evaluate_multiseed as multi
from thesis import delayed_oracle as replay
from thesis.train_finetune_ppo import digest
from thesis.analyze_expanded_validation import bootstrap

OUTPUT = multi.ROOT / 'T17b_selected_checkpoint'
SEEDS = (42, 43, 44)
C = 'randomized'
# One fixed checkpoint for all seeds, chosen on the pilot only.
SELECTED = {'oracle_to_classical_51': ('oracle_to_classical', 51),
            'continued_classical_51': ('continued_classical', 51),
            'continued_prior_51': ('continued_prior', 51),
            'continued_randomized_51': ('continued_randomized', 51),
            'frozen_classical_0': ('oracle_to_classical', 0)}
ORIGINALS = ('original_classical', 'original_prior', 'original_randomized')
CANDIDATE = 'oracle_to_classical_51'
LABELS = (*SELECTED, *ORIGINALS)
FLAGS = replay.FLAGS
FIELDS = ('scenario', *multi.SCENARIO_FIELDS)


def pinned(seed):
    parents = multi.checkpoints(seed)
    cases = ev.get_cases(seed, parents)
    pilot = ev.read_csv(traj.OUTPUT / f'seed_{seed}' / 'checkpoint_evaluation.csv')
    result = {}
    for label, (case, budget) in SELECTED.items():
        target, final, _, config = cases[case]
        path = final.parent / f'model_{budget-1}.pt' if budget else parents['oracle']
        rows = [r for r in pilot if r['case'] == case and int(r['iterations']) == budget]
        assert len(rows) == 128 and len({r['geometry'] for r in rows}) == 128
        assert all(int(r['seed']) == seed and r['condition'] == C for r in rows)
        assert all(Path(r['checkpoint']).resolve() == path.resolve() for r in rows)
        hashes = {tuple(r[k] for k in ('checkpoint_sha256','actor_hash','normalizer_hash')) for r in rows}
        assert len(hashes) == 1
        h, mh, nh = hashes.pop()
        assert digest(path) == h
        count = traj.PARENT_COUNT + (512 + budget*512*48 if budget else 0)
        result[label] = target, path, count, config, mh, nh
    return parents, result


def make_explicit(names, offset, refs):
    random.seed(2028+offset)
    np.random.seed(2028+offset)
    torch.manual_seed(2028+offset)
    cfg = replay.VesselEnvCfg(); cfg.num_envs = len(names)
    base = batches_mod.explicit_environment(names)(cfg, split='validation',
            geometry_seed=2028+offset, randomize=False)
    assert base.geometry_names == names
    rows = [refs['prior'][g] for g in names]
    def values(*fields):
        return torch.tensor([[float(r[f]) for f in fields] for r in rows],
                            device=base.device, dtype=base.pos.dtype)
    assert torch.allclose(base.pos, values('start_x','start_y'), atol=1e-5, rtol=0)
    assert torch.allclose(base.targets, values('target_x','target_y'), atol=1e-5, rtol=0)
    theta = values('true_k','true_ux','true_uy')
    base.actuation_multiplier.copy_(theta[:,0]); base.flow_x.copy_(theta[:,1]); base.flow_y.copy_(theta[:,2])
    base.actions.zero_(); base.compute_observation()
    assert torch.all(base.step_counter == 0) and math.isclose(base.dt,.1)
    assert torch.equal(base.get_dynamics_parameters(),theta)
    return base, rows, theta


def reference(seed,batch,names,parents):
    path = batches_mod.OUTPUT / f'seed_{seed}' / f'batch_{batch:02d}' / 'policy_evaluation.csv'
    rows,sig = batches_mod.validate_results(path,names)
    groups = {p:{} for p in multi.POLICIES}
    for r in rows:
        assert Path(r['checkpoint']).resolve() == parents[r['policy']].resolve()
        if r['condition']==C: groups[r['policy']][r['geometry']]=r
    assert all(set(g)==set(names) for g in groups.values())
    return groups,sig


def check_replay(rows,old):
    assert len(rows)==len(old)
    for r in rows:
        b=old[r['geometry']]
        assert all(r[f]==b[f] for f in FIELDS)
        assert all(multi.flag(r[f])==multi.flag(b[f]) for f in FLAGS), (r,b)
        assert int(r['steps'])==int(float(b['steps']))
        assert math.isclose(float(r['reward']),float(b['reward']),abs_tol=1e-4,rel_tol=1e-5)


def stamp(r,seed,batch,label,origin):
    return dict(seed=seed,batch=batch,case=label,record_source=origin,
        **{f:r[f] for f in FIELDS},steps=int(float(r['steps'])),reward=float(r['reward']),
        **{f:multi.flag(r[f]) for f in FLAGS},checkpoint=r['checkpoint'],
        checkpoint_sha256=r.get('checkpoint_sha256',''),actor_hash=r.get('actor_hash',''),
        normalizer_hash=r.get('normalizer_hash',''))


def run_batch(seed,batch,names,parents,selected):
    dest=OUTPUT/f'seed_{seed}'/f'batch_{batch:02d}'
    if dest.exists(): raise FileExistsError(f'{dest} exists; preserve and inspect.')
    old,sig=reference(seed,batch,names,parents)
    for other in SEEDS:
        if other != seed:
            _,other_sig=reference(other,batch,names,multi.checkpoints(other))
            assert sig==other_sig
    # Reuse the verified T17a rollout with the exact T13d disturbance offset.
    offset=10000*batch
    run=batches_mod.offset_seed_call(traj.run,'torch.manual_seed',offset)
    original=(traj.N,replay.make_env)
    records=[]; initial=None
    try:
        traj.N=len(names)
        replay.make_env=lambda refs: make_explicit(names,offset,refs)
        refs={(C,'prior'):old['prior']}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            parent=parents['prior']
            rows,initial,_,_=run(C,'prior_replay','prior',parent,traj.PARENT_COUNT,
                    multi.metadata(parent,'training_config.json'),refs,root/'replay')
            assert rows[0]['actor_hash']==multi.metadata(parent,'training_summary.json')['final_model_hash']
            check_replay(rows,old['prior'])
            print('Original prior replay PASSED',flush=True)
            for label,(target,path,count,config,mh,nh) in selected.items():
                rows,raw,_,_=run(C,label,target,path,count,config,refs,root/label)
                assert torch.equal(initial,raw)
                assert all(r['actor_hash']==mh and r['normalizer_hash']==nh for r in rows)
                records.extend(stamp(r,seed,batch,label,'new_rollout') for r in rows)
            for label in ORIGINALS:
                p=label.removeprefix('original_')
                records.extend(stamp(r,seed,batch,label,'T13d_reference') for r in old[p].values())
    finally:
        traj.N,replay.make_env=original
    validate(records,seed,batch,names)
    dest.mkdir(parents=True,exist_ok=False)
    ev.write_csv(dest/'policy_evaluation.csv',records)
    print(f'Seed {seed}, batch {batch}: {5*len(names)} new, {len(names)} prior replays, {3*len(names)} reused; PASSED',flush=True)


def validate(rows,seed,batch,names):
    index={(r['case'],r['geometry']):r for r in rows}
    assert len(index)==len(rows)==len(LABELS)*len(names)
    assert set(index)=={(c,g) for c in LABELS for g in names}
    for (c,g),r in index.items():
        assert int(r['seed'])==seed and int(r['batch'])==batch
        assert all(r[f]==index[CANDIDATE,g][f] for f in FIELDS)
        assert 1<=int(r['steps'])<=1501 and math.isfinite(float(r['reward']))
        assert any(multi.flag(r[f]) for f in FLAGS)
    return index


def report(plan):
    complete=[]; data={}
    for s in SEEDS:
        for b in range(1,16):
            path=OUTPUT/f'seed_{s}'/f'batch_{b:02d}'/'policy_evaluation.csv'
            if path.is_file():
                data[s,b]=validate(ev.read_csv(path),s,b,plan[b])
                complete.append((s,b))
    print('\nT17b LOCKED CHECKPOINT VALIDATION SUMMARY')
    print('seed,batches,geometries,case,successes,success_pct,collision_pct,timeout_pct')
    for s in SEEDS:
        bs=[b for ss,b in complete if ss==s]
        if not bs: continue
        for c in LABELS:
            rows=[data[s,b][c,g] for b in bs for g in plan[b]]
            n=len(rows); k=sum(multi.flag(r['success']) for r in rows)
            col=sum(multi.flag(r['collision']) for r in rows)
            timeout=sum(multi.flag(r['timeout']) for r in rows)
            print(f'{s},{len(bs)},{n},{c},{k},{100*k/n:.4f},{100*col/n:.4f},{100*timeout/n:.4f}')
    n=sum(len(plan[b]) for s,b in complete)
    print('Verified seed-batches:',len(complete),'/ 45')
    print('New outcomes:',5*n,'; prior replays:',n,'; reused baseline outcomes:',3*n)
    if len(complete)==45:
        names=[(b,g) for b in range(1,16) for g in plan[b]]
        assert len(names)==1846
        scores={c:np.array([[multi.flag(data[s,b][c,g]['success']) for b,g in names] for s in SEEDS],dtype=np.int8) for c in LABELS}
        refs=[c for c in LABELS if c!=CANDIDATE]
        delta=np.stack([100*(scores[CANDIDATE]-scores[c]).mean(axis=0) for c in refs],axis=1)
        ci=bootstrap(delta)
        print('case,mean_success_pct')
        for c in LABELS: print(f'{c},{100*scores[c].mean():.4f}')
        print('candidate_vs,delta_pp,scenario_bootstrap_low_pp,scenario_bootstrap_high_pp')
        for i,c in enumerate(refs): print(f'{c},{delta[:,i].mean():.4f},{ci[0,i]:.4f},{ci[1,i]:.4f}')
        print('T17b ALL LOCKED CHECKPOINT VALIDATION CHECKS PASSED')
    else: print('T17b AVAILABLE BATCH CHECKS PASSED')
    print('Output:',OUTPUT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=[42])
    parser.add_argument('--batches',nargs='+',type=int,choices=range(1,16),default=[1])
    args=parser.parse_args()
    assert len(set(args.seeds))==len(args.seeds) and len(set(args.batches))==len(args.batches)
    torch.set_num_threads(2)
    plan=batches_mod.plan_batches()
    import json
    assert json.loads((batches_mod.OUTPUT/'batch_plan.json').read_text()) == {'manifest_sha256':batches_mod.MANIFEST_HASH,'batch_size':128,'batch_seed_offset':10000,'batches':plan}
    for s in args.seeds:
        parents,selected=pinned(s)
        for b in args.batches: run_batch(s,b,plan[b],parents,selected)
    report(plan)


if __name__=='__main__': main()
