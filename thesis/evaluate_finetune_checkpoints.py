"""T17a: checkpoint trajectory diagnostic. Run from mr-nav, no training.
Randomized pilot scenarios only. Zero-budget and final outcomes from validated
T14c/T12b and T16b are compared; final checkpoints are replayed for integrity.
"""
import argparse
import math
import tempfile
from pathlib import Path

import torch
from thesis import evaluate_finetune_ppo as ev
from thesis import evaluate_multiseed as multi
from thesis import delayed_oracle as replay
from thesis.train_finetune_ppo import CASES, digest, verify_gru
from thesis.evaluate_fixed_policy_inputs import state_hash
from thesis.train_ppo import model_fingerprint
from thesis.adaptive_vessel_env import AdaptiveVesselEnv
from thesis.gru_adaptive_vessel_env import GRUAdaptiveVesselEnv
from thesis.dynamics_control_env import OracleVesselEnv, ConstantPriorVesselEnv
from thesis.online_gru_estimator import DEFAULT_CHECKPOINT
from cfg.vessel_env_cfg import VesselEnvActorCriticCfg
from cfg.alg_cfg import PPOCfg, RunnerCfg
from alg.on_policy_runner import OnPolicyRunner

N = ev.N
C = 'randomized'
SEEDS = (42,43,44)
INDICES = (0,25,50,75,99)
BUDGETS = (0,1,26,51,76,100)
OUTPUT = multi.ROOT / 'T17a_checkpoint_trajectory'
PARENT_COUNT = 12288512
FLAGS = replay.FLAGS

def run(condition, label, target, path, expected_count, config, refs, log_dir):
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
    saved = torch.load(path, map_location='cpu', weights_only=True)
    for module, key in ((actor, 'model_state_dict'), (norm, 'obs_norm_state_dict')):
        tensors = module.state_dict()
        assert set(tensors) == set(saved[key])
        assert all(torch.equal(v.detach().cpu(), saved[key][k])
                   and torch.isfinite(v).all().item() for k, v in tensors.items())
    assert norm.count.item() == expected_count, (path, norm.count.item(), expected_count)
    rates = [float(g['lr']) for g in saved['optimizer_state_dict']['param_groups']]
    assert rates and all(math.isfinite(v) and v > 0 for v in rates)
    assert len(set(rates)) == 1
    checkpoint_iter = int(saved['iter'])
    del saved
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
    return rows,initial_raw,checkpoint_iter,rates[0]



def reference_groups(rows, key, names):
    groups = {k:{} for k in names}
    for r in rows:
        g = groups[r[key]]
        assert r['geometry'] not in g
        g[r['geometry']] = r
    assert all(len(g)==N for g in groups.values())
    return groups


def stamp(row, seed, case, iterations, path, actor_hash, norm_hash,
          file_hash, checkpoint_iter, lr, origin):
    return dict(seed=seed, condition=C, case=case, iterations=iterations,
        additional_transitions=iterations*512*48,
        checkpoint_iter=checkpoint_iter, learning_rate=lr, record_source=origin,
        scenario=row['scenario'], **{f:row[f] for f in multi.SCENARIO_FIELDS},
        steps=int(float(row['steps'])), reward=float(row['reward']),
        checkpoint=str(path),checkpoint_sha256=file_hash,actor_hash=actor_hash,
        normalizer_hash=norm_hash,**{f:multi.flag(row[f]) for f in FLAGS})


def summarize(rows, seed):
    index={}
    for r in rows:
        k=(r['case'],int(r['iterations']),r['geometry'])
        assert k not in index
        assert int(r['seed'])==seed and r['condition']==C
        index[k]=r
    assert len(index)==len(CASES)*len(BUDGETS)*N
    names=sorted(r['geometry'] for r in rows if r['case']=='continued_prior' and int(r['iterations'])==0)
    assert len(names)==len(set(names))==N
    result=[]
    for case in CASES:
        zero=[index[case,0,g] for g in names]
        for i in BUDGETS:
            group=[index[case,i,g] for g in names]
            for r,b in zip(group,zero):
                assert all(r[f]==b[f] for f in ('scenario',*multi.SCENARIO_FIELDS))
                ref=index['continued_prior',0,r['geometry']]
                assert all(r[f]==ref[f] for f in ('scenario',*multi.SCENARIO_FIELDS))
            a=[multi.flag(r['success']) for r in group]; b=[multi.flag(r['success']) for r in zero]
            wins=sum(x==1 and y==0 for x,y in zip(a,b))
            losses=sum(x==0 and y==1 for x,y in zip(a,b))
            assert sum(a)-sum(b)==wins-losses
            result.append(dict(seed=seed,case=case,iterations=i,episodes=N,
                successes=sum(a),success_pct=100*sum(a)/N,
                wins_vs_start=wins,losses_vs_start=losses,delta_vs_start_pp=100*(wins-losses)/N,
                **{f'{f}_pct':100*sum(multi.flag(r[f]) for r in group)/N for f in FLAGS if f!='success'},
                mean_steps=sum(float(r['steps']) for r in group)/N,
                mean_reward=sum(float(r['reward']) for r in group)/N,
                learning_rate=group[0]['learning_rate']))
    return result


def run_seed(seed):
    dest=OUTPUT/f'seed_{seed}'
    if dest.exists(): raise FileExistsError(f'{dest} already exists; preserve and inspect.')
    parents=multi.checkpoints(seed)
    source=multi.REFERENCE if seed==42 else multi.OUTPUT/f'seed_{seed}/policy_evaluation.csv'
    sig,_=multi.read_results(source)
    assert sig==multi.read_results(multi.REFERENCE)[0]
    refs={(c,p):{} for c in multi.CONDITIONS for p in multi.POLICIES}
    for r in ev.read_csv(source):
        group=refs[r['condition'],r['policy']]
        assert r['geometry'] not in group
        group[r['geometry']]=r
    frozen=reference_groups(ev.read_csv(multi.ROOT/'T14c_fixed_policy_inputs'/f'seed_{seed}'/'input_ablation.csv'),
        'input_source',('true','classical','gru','prior'))
    final=reference_groups([r for r in ev.read_csv(ev.OUTPUT/f'seed_{seed}'/'policy_evaluation.csv') if r['condition']==C], 'case', CASES)
    cases=ev.get_cases(seed,parents)
    rows=[]; initial=None
    with tempfile.TemporaryDirectory() as tmp:
        for case,(target,path,summary,config) in cases.items():
            source_mode,_=CASES[case]
            parent=parents[source_mode]
            cfg=multi.metadata(path,'training_config.json')
            parent_hash=digest(parent)
            assert parent_hash==cfg['parent_checkpoint_sha256']
            start=frozen[target] if case.startswith('oracle_to_') else refs[C,target]
            if case.startswith('oracle_to_'):
                assert all(int(r['seed'])==seed and r['actor_hash']==cfg['initial_model_hash']
                    and r['normalizer_hash']==cfg['initial_normalizer_hash']
                    and Path(r['policy_checkpoint']).resolve()==parent.resolve() for r in start.values())
            for r in start.values():
                rows.append(stamp(r,seed,case,0,parent,cfg['initial_model_hash'],cfg['initial_normalizer_hash'],
                    parent_hash,499,'','T14c_frozen' if case.startswith('oracle_to_') else 'T12b_original'))
            for idx in INDICES:
                p=path.parent/f'model_{idx}.pt'
                assert p.is_file(), p
                iterations=idx+1
                expected=PARENT_COUNT+512+iterations*512*48
                result,raw,stored_iter,lr=run(C,case,target,p,expected,config,refs,Path(tmp)/case/str(idx))
                if initial is None: initial=raw
                else: assert torch.equal(initial,raw)
                # The normalizer count checks the actual number of observations;
                # record the stored iteration independently of filename semantics.
                if idx==99:
                    assert stored_iter==99 and result[0]['actor_hash']==summary['final_model_hash']
                    assert result[0]['normalizer_hash']==summary['final_normalizer_hash']
                    assert math.isclose(lr,summary['final_learning_rate'],rel_tol=1e-12)
                    ev.verify_replay(result,final[case])
                    for r in result:
                        old=final[case][r['geometry']]
                        assert all(r[f]==old[f] for f in ('checkpoint_sha256','actor_hash','normalizer_hash'))
                for r in result:
                    rows.append(stamp(r,seed,case,iterations,p,r['actor_hash'],r['normalizer_hash'],
                        r['checkpoint_sha256'],stored_iter,lr,'T16b_replay' if idx==99 else 'new_intermediate'))
            assert digest(parent)==parent_hash
    summary=summarize(rows,seed)
    dest.mkdir(parents=True,exist_ok=False)
    ev.write_csv(dest/'checkpoint_evaluation.csv',rows)
    ev.write_csv(dest/'checkpoint_summary.csv',summary)
    print(f'Seed {seed}: 3584 new intermediate outcomes, 896 final replays, 896 reused starting outcomes; checks PASSED',flush=True)


def report():
    print('\nT17a CHECKPOINT TRAJECTORY SUMMARY')
    print('seed,case,successes_at_0,1,26,51,76,100')
    complete=[]; aggregate={case:[0]*len(BUDGETS) for case in CASES}
    for seed in SEEDS:
        p=OUTPUT/f'seed_{seed}'/'checkpoint_evaluation.csv'
        if not p.is_file(): continue
        rows=ev.read_csv(p)
        data=summarize(rows,seed)
        complete.append(seed)
        for case in CASES:
            counts=[r['successes'] for r in data if r['case']==case]
            print(f'{seed},{case},'+','.join(map(str,counts)))
            aggregate[case]=[a+b for a,b in zip(aggregate[case],counts)]
    if complete:
        print('Mean success percent across available seeds (descriptive):')
        print('case,0,1,26,51,76,100')
        for case,counts in aggregate.items():
            print(case+','+','.join(f'{100*n/(N*len(complete)):.4f}' for n in counts))
    print('Verified seeds:',complete)
    print('New intermediate outcomes:',len(complete)*3584)
    print('Final replay outcomes:',len(complete)*896)
    print('Reused starting outcomes:',len(complete)*896)
    print('Output:',OUTPUT)
    print('T17a THREE-SEED CHECKPOINT DIAGNOSTIC PASSED' if len(complete)==3 else 'T17a AVAILABLE SEED CHECKS PASSED')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=[42])
    args=parser.parse_args()
    assert len(args.seeds)==len(set(args.seeds))
    torch.set_num_threads(2)
    for seed in args.seeds: run_seed(seed)
    report()


if __name__=='__main__': main()
