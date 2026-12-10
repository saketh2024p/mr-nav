"""T18b: matched fixed-rate PPO evaluation. No training or held-out test access.
Use T17b's scenario/replay protocol and its saved adaptive-rate reference outcomes.
"""
import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from thesis import evaluate_selected_checkpoint as old
from thesis import evaluate_finetune_checkpoints as traj
from thesis import evaluate_finetune_ppo as ev
from thesis import evaluate_validation_batches as batches
from thesis import evaluate_multiseed as multi
from thesis import delayed_oracle as replay
from thesis.train_conservative_ppo import CASES, digest
from thesis.analyze_expanded_validation import bootstrap

OUTPUT = multi.ROOT / 'T18b_conservative_evaluation'
SEEDS = old.SEEDS
COUNT = 13542400
FIXED = tuple('fixed_'+c+'_51' for c in CASES)
CANDIDATE = FIXED[0]
LABELS = (*FIXED, *old.LABELS)
PAIRS = tuple((c, c.removeprefix('fixed_')) for c in FIXED) + tuple(
    (CANDIDATE, c) for c in (*FIXED[1:], *old.LABELS) if c != CANDIDATE.removeprefix('fixed_'))


def verify_models(seed):
    parents, adaptive = old.pinned(seed)
    models = {}
    for case, (source, target) in CASES.items():
        paths = list((multi.ROOT/'T18a_conservative'/case/f'seed_{seed}').rglob('model_50.pt'))
        assert len(paths) == 1, (case, seed, paths)
        path = paths[0]
        cfg = multi.metadata(path, 'training_config.json')
        s = multi.metadata(path, 'training_summary.json')
        parent = parents[source]
        adaptive_cfg = multi.metadata(adaptive[case+'_51'][1], 'training_config.json')
        # Compare entire saved configurations, except intended schedule and run length.
        differences = {k for k in set(cfg)|set(adaptive_cfg) if cfg.get(k) != adaptive_cfg.get(k)}
        assert differences == {'iterations','expected_transitions','total_training_transitions','learning_rate_schedule'}, differences
        for k,v in dict(case=case, seed=seed, stage2_seed=1000+seed, smoke=False,
                parent_mode=source, mode=target, iterations=51, num_envs=512,
                steps_per_env=48, batch_size=24576, expected_transitions=1253376,
                total_training_transitions=13541376, initial_normalizer_count=12288512,
                initial_learning_rate=0.0001, learning_rate_schedule='fixed',
                dataset_split='train', geometry_seed=42).items():
            assert cfg[k] == v, (case,k,cfg[k],v)
        for k,v in dict(case=case, seed=seed, stage2_seed=1000+seed, smoke=False,
                actual_transitions=1253376, total_training_transitions=13541376,
                normalizer_count=COUNT, expected_normalizer_count=COUNT,
                final_learning_rate=0.0001).items():
            assert s[k] == v, (case,k,s[k],v)
        for k in ('parent_checkpoint_unchanged','pretrained_weights_matched','optimizer_reset_verified',
                  'checkpoint_matches','finite_parameters','normalizer_saved','weights_changed','fixed_learning_rate_verified'):
            assert s[k] is True, (case,k)
        assert Path(s['checkpoint']).resolve() == path.resolve()
        assert Path(cfg['parent_checkpoint']).resolve() == parent.resolve()
        assert cfg['parent_checkpoint_sha256'] == digest(parent)
        assert cfg['initial_model_hash'] == s['initial_model_hash'] == multi.metadata(parent,'training_summary.json')['final_model_hash']
        assert s['final_model_hash'] != s['initial_model_hash']
        assert multi.metadata(path,'training_geometries.json') == multi.metadata(adaptive[case+'_51'][1],'training_geometries.json')
        saved = torch.load(path,map_location='cpu',weights_only=True)
        assert saved['iter'] == 50 and saved['obs_norm_state_dict']['count'].item() == COUNT
        assert all(g['lr']==0.0001 for g in saved['optimizer_state_dict']['param_groups'])
        del saved
        models['fixed_'+case+'_51'] = (target,path,cfg['target_stage1_config'],s['final_model_hash'],s['final_normalizer_hash'],digest(path))
    print(f'Seed {seed}: four fixed-rate training records and matched adaptive-rate configurations PASSED',flush=True)
    return parents,models,adaptive


def old_rows(seed,batch,names,adaptive):
    path = old.OUTPUT/f'seed_{seed}'/f'batch_{batch:02d}'/'policy_evaluation.csv'
    rows = ev.read_csv(path)
    idx = old.validate(rows,seed,batch,names)
    for label,(_,checkpoint,_,_,mh,nh) in adaptive.items():
        h = digest(checkpoint)
        for g in names:
            r = idx[label,g]
            assert Path(r['checkpoint']).resolve()==checkpoint.resolve()
            assert (r['checkpoint_sha256'],r['actor_hash'],r['normalizer_hash'])==(h,mh,nh)
    return idx


def validate(rows,seed,batch,names):
    index={(r['case'],r['geometry']):r for r in rows}
    assert len(index)==len(rows)==len(LABELS)*len(names)
    assert set(index)=={(c,g) for c in LABELS for g in names}
    for (c,g),r in index.items():
        assert int(r['seed'])==seed and int(r['batch'])==batch
        assert all(r[f]==index[CANDIDATE,g][f] for f in old.FIELDS)
        assert 1<=int(r['steps'])<=1501 and math.isfinite(float(r['reward']))
        assert any(multi.flag(r[f]) for f in old.FLAGS)
    return index


def run_batch(seed,batch,names,parents,models,adaptive):
    dest=OUTPUT/f'seed_{seed}'/f'batch_{batch:02d}'
    if dest.exists(): raise FileExistsError(f'{dest} exists; preserve and inspect.')
    prior_results,_=old.reference(seed,batch,names,parents)
    previous=old_rows(seed,batch,names,adaptive)
    for label in old.ORIGINALS:
        p=label.removeprefix('original_')
        old.check_replay([previous[label,g] for g in names],prior_results[p])
    offset=10000*batch
    run=batches.offset_seed_call(traj.run,'torch.manual_seed',offset)
    saved_globals=(traj.N,replay.make_env)
    records=[]
    try:
        traj.N=len(names)
        replay.make_env=lambda refs: old.make_explicit(names,offset,refs)
        refs={(old.C,'prior'):prior_results['prior']}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=parents['prior']
            rows,initial,_,_=run(old.C,'prior_replay','prior',p,traj.PARENT_COUNT,
                    multi.metadata(p,'training_config.json'),refs,root/'replay')
            assert rows[0]['actor_hash']==multi.metadata(p,'training_summary.json')['final_model_hash']
            old.check_replay(rows,prior_results['prior'])
            for label,(target,path,cfg,mh,nh,h) in models.items():
                rows,raw,it,lr=run(old.C,label,target,path,COUNT,cfg,refs,root/label)
                assert torch.equal(initial,raw) and it==50 and lr==0.0001
                assert all((r['checkpoint_sha256'],r['actor_hash'],r['normalizer_hash'])==(h,mh,nh) for r in rows)
                records.extend(old.stamp(r,seed,batch,label,'new_fixed_rate') for r in rows)
        for label in old.LABELS:
            records.extend(old.stamp(previous[label,g],seed,batch,label,'T17b_reference') for g in names)
    finally:
        traj.N,replay.make_env=saved_globals
    validate(records,seed,batch,names)
    dest.mkdir(parents=True,exist_ok=False)
    ev.write_csv(dest/'policy_evaluation.csv',records)
    print(f'Seed {seed}, batch {batch}: {4*len(names)} new, {len(names)} prior replays, {8*len(names)} reused; PASSED',flush=True)


def report(plan):
    data={}
    for s in SEEDS:
        for b in range(1,16):
            p=OUTPUT/f'seed_{s}'/f'batch_{b:02d}'/'policy_evaluation.csv'
            if p.is_file(): data[s,b]=validate(ev.read_csv(p),s,b,plan[b])
    print('\nT18b CONSERVATIVE EVALUATION SUMMARY')
    print('seed,batches,geometries,case,successes,success_pct,collision_pct,timeout_pct')
    for s in SEEDS:
        bs=[b for ss,b in data if ss==s]
        if not bs: continue
        for c in LABELS:
            rows=[data[s,b][c,g] for b in bs for g in plan[b]]
            n=len(rows)
            k,col,to=(sum(multi.flag(r[f]) for r in rows) for f in ('success','collision','timeout'))
            print(f'{s},{len(bs)},{n},{c},{k},{100*k/n:.4f},{100*col/n:.4f},{100*to/n:.4f}')
    n=sum(len(plan[b]) for s,b in data)
    print('Verified seed-batches:',len(data),'/ 45')
    print('New outcomes:',4*n,'; prior replays:',n,'; reused reference outcomes:',8*n)
    if len(data)==45:
        names=[(b,g) for b in range(1,16) for g in plan[b]]
        assert len(names)==1846
        scores={c:np.array([[multi.flag(data[s,b][c,g]['success']) for b,g in names] for s in SEEDS],dtype=np.int8) for c in LABELS}
        delta=np.stack([100*(scores[a]-scores[b]).mean(axis=0) for a,b in PAIRS],axis=1)
        ci=bootstrap(delta)
        print('case,mean_success_pct')
        for c in LABELS: print(f'{c},{100*scores[c].mean():.4f}')
        print('case,reference,delta_pp,scenario_bootstrap_low_pp,scenario_bootstrap_high_pp')
        for i,(a,b) in enumerate(PAIRS): print(f'{a},{b},{delta[:,i].mean():.4f},{ci[0,i]:.4f},{ci[1,i]:.4f}')
        print('T18b ALL CONSERVATIVE EVALUATION CHECKS PASSED')
    else: print('T18b AVAILABLE BATCH CHECKS PASSED')
    print('Output:',OUTPUT)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=[42])
    p.add_argument('--batches',nargs='+',type=int,choices=range(1,16),default=[1])
    args=p.parse_args()
    assert len(set(args.seeds))==len(args.seeds) and len(set(args.batches))==len(args.batches)
    torch.set_num_threads(2)
    plan=batches.plan_batches()
    assert json.loads((batches.OUTPUT/'batch_plan.json').read_text())==dict(manifest_sha256=batches.MANIFEST_HASH,batch_size=128,batch_seed_offset=10000,batches=plan)
    verified={s:verify_models(s) for s in SEEDS}
    print('ALL 12 FIXED-RATE TRAINING RECORDS VERIFIED',flush=True)
    for s in args.seeds:
        for b in args.batches: run_batch(s,b,plan[b],*verified[s])
    report(plan)


if __name__=='__main__': main()
