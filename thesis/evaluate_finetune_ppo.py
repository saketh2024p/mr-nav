"""T16b: equal-budget warm-start policy evaluation on the original pilot.
Run from mr-nav. No training or changes to existing checkpoints/results.
"""
import argparse
import csv
import math
import tempfile
from pathlib import Path

import torch
from thesis import delayed_oracle as replay
from thesis import evaluate_multiseed as multi
from thesis.train_finetune_ppo import CASES, digest, verify_gru
from thesis.evaluate_fixed_policy_inputs import state_hash
from thesis.train_ppo import model_fingerprint
from thesis.analyze_multiseed import paired
from thesis.adaptive_vessel_env import AdaptiveVesselEnv
from thesis.gru_adaptive_vessel_env import GRUAdaptiveVesselEnv
from thesis.dynamics_control_env import OracleVesselEnv, ConstantPriorVesselEnv
from thesis.online_gru_estimator import DEFAULT_CHECKPOINT
from cfg.vessel_env_cfg import VesselEnvActorCriticCfg
from cfg.alg_cfg import PPOCfg, RunnerCfg
from alg.on_policy_runner import OnPolicyRunner

N = 128
ROOT = multi.ROOT
OUTPUT = ROOT / 'T16b_finetune_evaluation'
FLAGS = replay.FLAGS
COMPARISONS = tuple((a, b) for a in ('oracle_to_classical','oracle_to_gru')
    for b in ('continued_classical' if a.endswith('classical') else 'continued_gru',
              'continued_prior','continued_randomized','continued_oracle'))


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def get_cases(seed, parents):
    result = {}
    for case, (source, target) in CASES.items():
        paths = list((ROOT/'T16a_finetune'/case/f'seed_{seed}').rglob('model_99.pt'))
        assert len(paths) == 1, (case, paths)
        path = paths[0]
        cfg = multi.metadata(path,'training_config.json')
        s = multi.metadata(path,'training_summary.json')
        parent = parents[source]
        pc = multi.metadata(parent,'training_config.json')
        ps = multi.metadata(parent,'training_summary.json')
        assert cfg['case'] == s['case'] == case
        assert cfg['seed'] == s['seed'] == seed
        assert cfg['stage2_seed'] == s['stage2_seed'] == 1000+seed
        assert cfg['parent_mode'] == source and cfg['mode'] == target
        assert cfg['smoke'] is False and s['smoke'] is False
        assert cfg['iterations'] == 100 and cfg['num_envs'] == 512 and cfg['steps_per_env'] == 48
        assert cfg['dataset_split'] == 'train' and cfg['geometry_seed'] == 42
        assert cfg['geometry_manifest_hash'] == pc['geometry_manifest_hash']
        assert cfg['optimizer_strategy'] == 'fresh_adam' and cfg['normalizer_strategy'] == 'restore_and_update'
        assert cfg['initial_learning_rate'] == 1e-4 and cfg['learning_rate_schedule'] == 'adaptive'
        assert s['actual_transitions'] == 2457600 and s['total_training_transitions'] == 14745600
        assert s['normalizer_count'] == s['expected_normalizer_count'] == 14746624
        assert cfg['initial_model_hash'] == s['initial_model_hash'] == ps['final_model_hash']
        assert cfg['parent_checkpoint_sha256'] == digest(parent)
        assert Path(cfg['parent_checkpoint']).resolve() == parent.resolve()
        assert Path(s['checkpoint']).resolve() == path.resolve()
        assert cfg['target_stage1_config'] == multi.metadata(parents[target],'training_config.json')
        assert multi.metadata(path,'training_geometries.json')['geometry_names'] == multi.metadata(parent,'training_geometries.json')['geometry_names']
        assert cfg['observation_size'] == (77 if target == 'randomized' else 80)
        for field in ('parent_checkpoint_unchanged','pretrained_weights_matched','optimizer_reset_verified','checkpoint_matches','finite_parameters','normalizer_saved','weights_changed'):
            assert s[field] is True, (case,field)
        result[case] = (target,path,s,cfg['target_stage1_config'])
    assert len({result[c][2]['final_model_hash'] for c in CASES}) == len(CASES)
    print('Seven training records, parent digests and geometry orders: PASSED',flush=True)
    return result


def run(condition, label, target, path, summary, config, refs, log_dir):
    base, scenarios, theta = replay.make_env({'prior': refs[condition,'prior']})
    if target == 'classical':
        env = AdaptiveVesselEnv(base)
    elif target == 'gru':
        env = GRUAdaptiveVesselEnv(base,checkpoint_path=DEFAULT_CHECKPOINT)
        verify_gru(env,config)
    elif target == 'oracle':
        env = OracleVesselEnv(base)
    elif target == 'prior':
        env = ConstantPriorVesselEnv(base)
    elif target == 'randomized':
        env = base
    else:
        raise ValueError(target)
    adaptive = target in ('classical','gru')
    cfg = RunnerCfg(); cfg.batch_size=N*48; cfg.log_dir=str(log_dir)
    runner = OnPolicyRunner(env,VesselEnvActorCriticCfg(),PPOCfg(),cfg,visualize=False)
    checkpoint_hash = digest(path)
    runner.load(str(path),load_optimizer=False)
    actor, norm = runner.alg.actor_critic, runner.obs_normalizer
    actor.eval(); norm.eval()
    mh, nh = model_fingerprint(actor), state_hash(norm)
    assert mh == summary['final_model_hash']
    assert norm.count.item() == summary['normalizer_count']
    if 'final_normalizer_hash' in summary:
        assert nh == summary['final_normalizer_hash']
    assert norm.mean.shape == (env.num_obs,)
    active = torch.ones(N,dtype=torch.bool,device=base.device)
    reward_sum = torch.zeros(N,dtype=torch.float64,device=base.device)
    rows = []; max_error = 0.
    initial = env.get_observations()
    assert initial.shape == (N,env.num_obs)
    initial_raw = initial[:,:77].cpu().clone()
    with torch.inference_mode():
        for step in range(1,base.max_episode_length+2):
            obs = env.get_observations()
            assert torch.isfinite(obs).all() and torch.equal(obs[:,:77],base.get_observations())
            if adaptive:
                assert torch.all(env.estimator.count[active] == step-1)
            elif target == 'oracle':
                assert torch.equal(obs[active,77:],theta[active])
            elif target == 'prior':
                assert torch.equal(obs[:,77:],theta.new_tensor([1.,0.,0.]).expand_as(theta))
            actions = actor.act_inference(norm(obs))
            assert torch.isfinite(actions).all()
            previous = base.pos.clone()
            torch.manual_seed(3000+step)
            _, rewards, dones, _ = env.step(actions)
            done = dones.bool().reshape(-1)
            terminal, valid = active & done, active & ~done
            reward_sum += torch.where(active,rewards.reshape(-1),0.).double()
            if adaptive:
                assert torch.all(env.estimator.count[valid] == step)
                assert torch.all(env.estimator.count[terminal] == 0)
            if valid.any():
                error = (((base.pos-previous)/base.dt)[valid]-base.vel[valid]).abs().max().item()
                assert error < 1e-4
                max_error=max(max_error,error)
            for i in terminal.nonzero(as_tuple=False).flatten().tolist():
                ref = scenarios[i]
                flags = dict(success=int(base.targets_reached[i].item()),collision=int(not base.in_vessel[i].item()),out_of_bounds=int(base.out_of_bound_buffer[i].item()),timeout=int(step>base.max_episode_length))
                assert any(flags.values())
                rows.append(dict(condition=condition,case=label,scenario=ref['scenario'],
                    **{f:ref[f] for f in multi.SCENARIO_FIELDS},steps=step,reward=reward_sum[i].item(),
                    checkpoint=str(path),checkpoint_sha256=checkpoint_hash,actor_hash=mh,normalizer_hash=nh,**flags))
            active &= ~terminal
            if not active.any(): break
    assert not active.any() and len(rows)==N and len({r['scenario'] for r in rows})==N
    assert not actor.training and not norm.training
    assert model_fingerprint(actor)==mh and state_hash(norm)==nh and digest(path)==checkpoint_hash
    if target=='gru': verify_gru(env,config)
    print(f'{condition}, {label}: {sum(r["success"] for r in rows)}/{N} successes; max velocity error={max_error}',flush=True)
    return rows,initial_raw


def verify_replay(rows, ref):
    assert len(rows)==len(ref)==N
    for r in rows:
        old=ref[r['geometry']]
        assert r['scenario']==old['scenario']
        assert all(r[f]==old[f] for f in multi.SCENARIO_FIELDS)
        assert all(multi.flag(r[f])==multi.flag(old[f]) for f in FLAGS), (r,old)
        assert r['steps']==int(float(old['steps'])), (r,old)
        assert math.isclose(r['reward'],float(old['reward']),abs_tol=1e-4,rel_tol=1e-5), (r,old)


def summarize(rows,refs):
    index={(r['condition'],r['case'],r['geometry']):r for r in rows}
    assert len(index)==len(rows)==2*len(CASES)*N
    performance=[]; contrasts=[]
    for c in multi.CONDITIONS:
        names=sorted(refs[c,'prior'])
        assert len(names)==N
        for case in CASES:
            group=[index[c,case,g] for g in names]
            for r in group:
                old=refs[c,'prior'][r['geometry']]
                assert all(r[f]==old[f] for f in ('scenario',*multi.SCENARIO_FIELDS))
            performance.append(dict(condition=c,case=case,episodes=N,
                successes=sum(multi.flag(r['success']) for r in group),
                **{f'{f}_pct':100*sum(multi.flag(r[f]) for r in group)/N for f in FLAGS},
                mean_steps=sum(float(r['steps']) for r in group)/N,mean_reward=sum(float(r['reward']) for r in group)/N))
        for a,b in COMPARISONS:
            contrasts.append(dict(condition=c,policy=a,reference=b,**paired(
                [multi.flag(index[c,a,g]['success']) for g in names],
                [multi.flag(index[c,b,g]['success']) for g in names])))
        # Parent comparisons are descriptive; extra training is a confound.
        for a,(_,target) in CASES.items():
            contrasts.append(dict(condition=c,policy=a,reference='stage1_'+target,**paired(
                [multi.flag(index[c,a,g]['success']) for g in names],
                [multi.flag(refs[c,target][g]['success']) for g in names])))
    return performance,contrasts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    args=parser.parse_args(); seed=args.seed
    dest=OUTPUT/f'seed_{seed}'
    if dest.exists(): raise FileExistsError(dest)
    torch.set_num_threads(2)
    parents=multi.checkpoints(seed)
    source=multi.REFERENCE if seed==42 else multi.OUTPUT/f'seed_{seed}/policy_evaluation.csv'
    multi.read_results(source)
    refs={(c,p):{} for c in multi.CONDITIONS for p in multi.POLICIES}
    for r in read_csv(source):
        group=refs[r['condition'],r['policy']]; assert r['geometry'] not in group
        group[r['geometry']]=r
    cases=get_cases(seed,parents)
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        for c in multi.CONDITIONS:
            # Check both architectures against the established pilot before new runs.
            initial=None
            for target in ('oracle','randomized'):
                p=parents[target]
                rows,raw=run(c,'stage1_'+target,target,p,multi.metadata(p,'training_summary.json'),multi.metadata(p,'training_config.json'),refs,Path(tmp)/c/target)
                verify_replay(rows,refs[c,target])
                if initial is None: initial=raw
                else: assert torch.equal(initial,raw)
            print(f'{c}: original 77/80-input endpoint replay PASSED',flush=True)
            for case,(target,path,summary,config) in cases.items():
                rows,raw=run(c,case,target,path,summary,config,refs,Path(tmp)/c/case)
                assert torch.equal(initial,raw)
                results.extend(rows)
    performance,contrasts=summarize(results,refs)
    dest.mkdir(parents=True,exist_ok=False)
    for name,rows in [('policy_evaluation.csv',results),('performance.csv',performance),('paired_comparisons.csv',contrasts)]: write_csv(dest/name,rows)
    print('\nT16b EQUAL-BUDGET EVALUATION SUMMARY')
    print('condition,case,successes,success_pct,collision_pct,out_of_bounds_pct,timeout_pct,mean_steps,mean_reward')
    for r in performance:
        print(','.join(str(r[k]) for k in ('condition','case','successes','success_pct','collision_pct','out_of_bounds_pct','timeout_pct','mean_steps','mean_reward')))
    print('\nRandomized dynamics, equal-budget contrasts:')
    for r in contrasts:
        if r['condition']=='randomized' and not r['reference'].startswith('stage1_'):
            print(f"{r['policy']} vs {r['reference']}: wins={r['wins']}, losses={r['losses']}, delta={r['difference_pp']:+.2f} pp, exact p={r['exact_mcnemar_p']:.4f}")
    print('Verified new outcomes:',len(results))
    print('Original replay outcomes:',4*N)
    print('Paired contrasts:',len(contrasts))
    print('Output:',dest)
    print('T16b EQUAL-BUDGET EVALUATION PASSED')


if __name__=='__main__': main()
