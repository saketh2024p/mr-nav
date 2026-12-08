import csv
import math
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from cfg.vessel_env_cfg import VesselEnvCfg, VesselEnvActorCriticCfg
from cfg.alg_cfg import PPOCfg, RunnerCfg
from alg.on_policy_runner import OnPolicyRunner
from thesis.split_vessel_env import SplitVesselEnv
from thesis.dynamics_control_env import OracleVesselEnv, ConstantPriorVesselEnv
from thesis.train_ppo import model_fingerprint
from thesis.analyze_paired_policies import read_flag

N = 128
DELAYS = (None, 0, 10, 20, 50, 100, 200, 500)
ROOT = Path('thesis/results')
SOURCE = ROOT / 'T10c_six_policy_evaluation/policy_evaluation.csv'
OUTPUT = ROOT / 'T11b_delayed_oracle'
CHECKPOINTS = {
    'prior': ROOT / 'T10b_control_expanded/prior/seed_42/ConstantPriorVesselEnv/20261207_24576_512_0/model_499.pt',
    'oracle': ROOT / 'T10b_control_expanded/oracle/seed_42/OracleVesselEnv/20261207_24576_512_0/model_499.pt',
}
HASHES = {
    'prior': 'b9c24eac8d8007f3462474d9bdf0e1ef3f29d8d636fe704e22111e21339372b4',
    'oracle': '5105dc737175d8312b33c96fb8122c2a94412f0fce12153f1fd13867d3158243',
}
FLAGS = ('success', 'collision', 'out_of_bounds', 'timeout')


def load_reference():
    refs = {p: {} for p in CHECKPOINTS}
    with SOURCE.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['condition'] == 'randomized' and r['policy'] in refs:
                group = refs[r['policy']]
                assert r['geometry'] not in group
                group[r['geometry']] = r
    assert all(len(g) == N for g in refs.values())
    assert set(refs['prior']) == set(refs['oracle'])
    fields = ('scenario', 'start_x', 'start_y', 'target_x', 'target_y',
              'true_k', 'true_ux', 'true_uy')
    for g in refs['prior']:
        assert all(refs['prior'][g][f] == refs['oracle'][g][f] for f in fields)
    return refs


def make_env(refs):
    random.seed(2028)
    np.random.seed(2028)
    torch.manual_seed(2028)
    cfg = VesselEnvCfg()
    cfg.num_envs = N
    base = SplitVesselEnv(cfg, split='validation', geometry_seed=2028,
                          randomize=False)
    assert set(base.geometry_names) == set(refs['prior'])
    rows = [refs['prior'][g] for g in base.geometry_names]
    def values(*fields):
        return torch.tensor([[float(r[f]) for f in fields] for r in rows],
                            device=base.device, dtype=base.pos.dtype)
    assert torch.allclose(base.pos, values('start_x', 'start_y'), atol=1e-5, rtol=0)
    assert torch.allclose(base.targets, values('target_x', 'target_y'), atol=1e-5, rtol=0)
    theta = values('true_k', 'true_ux', 'true_uy')
    base.actuation_multiplier.copy_(theta[:, 0])
    base.flow_x.copy_(theta[:, 1])
    base.flow_y.copy_(theta[:, 2])
    base.actions.zero_()
    base.compute_observation()
    assert torch.all(base.step_counter == 0)
    assert math.isclose(base.dt, .1)
    assert torch.equal(base.get_dynamics_parameters(), theta)
    return base, rows, theta


def load_policy(env, mode, log_dir):
    cfg = RunnerCfg()
    cfg.batch_size = N * 48
    cfg.log_dir = str(log_dir / mode)
    runner = OnPolicyRunner(env, VesselEnvActorCriticCfg(), PPOCfg(), cfg,
                            visualize=False)
    runner.load(str(CHECKPOINTS[mode]), load_optimizer=False)
    actor = runner.alg.actor_critic
    normalizer = runner.obs_normalizer
    actor.eval()
    normalizer.eval()
    assert model_fingerprint(actor) == HASHES[mode]
    assert normalizer.count.item() == 12288512
    return actor, normalizer


def run(delay, refs, log_dir, prior_trace=None):
    base, scenarios, theta = make_env(refs)
    prior_env = ConstantPriorVesselEnv(base)
    oracle_env = OracleVesselEnv(base)
    prior, pn = load_policy(prior_env, 'prior', log_dir)
    oracle, on = load_policy(oracle_env, 'oracle', log_dir)
    active = torch.ones(N, dtype=torch.bool, device=base.device)
    reward_sum = torch.zeros(N, device=base.device, dtype=torch.float64)
    switched = torch.zeros_like(active)
    records, trace = [], []
    max_velocity_error = 0.0

    with torch.inference_mode():
        for step in range(1, base.max_episode_length + 2):
            use_oracle = delay is not None and step - 1 >= delay
            if use_oracle:
                switched |= active
                actions = oracle.act_inference(on(oracle_env.get_observations()))
            else:
                actions = prior.act_inference(pn(prior_env.get_observations()))
            assert torch.isfinite(actions).all()
            previous = base.pos.clone()
            # Same global disturbance seed schedule as the original evaluator.
            torch.manual_seed(3000 + step)
            _, rewards, dones, _ = base.step(actions)
            done = dones.bool().reshape(-1)
            valid = active & ~done
            terminal = active & done
            reward_sum += torch.where(active, rewards.reshape(-1), 0.0).double()
            velocity = (base.pos - previous) / base.dt
            if valid.any():
                err = (velocity[valid] - base.vel[valid]).abs().max().item()
                max_velocity_error = max(max_velocity_error, err)
                assert err < 1e-4
            # Only use nonterminal displacement measurements.
            frame = dict(active=active.cpu().clone(), done=terminal.cpu().clone(),
                         valid=valid.cpu().clone(), action=actions.cpu().clone(),
                         pos=previous.cpu().clone(), next_pos=base.pos.cpu().clone(),
                         angle=torch.where(valid, base.actions[:, 0], 0.0).cpu().clone(),
                         velocity=torch.where(valid[:, None], velocity, 0.0).cpu().clone())
            if delay is None:
                trace.append(frame)
            elif not use_oracle:
                # The prefix must be identical to the never-switch trajectory.
                ref = prior_trace[step - 1]
                for key in ('active', 'done', 'valid'):
                    assert torch.equal(frame[key], ref[key]), (delay, step, key)
                for key, mask in (('action', frame['active']),
                                  ('pos', frame['active']),
                                  ('next_pos', frame['valid']),
                                  ('angle', frame['valid']),
                                  ('velocity', frame['valid'])):
                    assert torch.allclose(frame[key][mask], ref[key][mask],
                                          atol=1e-6, rtol=0), (delay, step, key)
            for i in terminal.nonzero(as_tuple=False).flatten().tolist():
                r = scenarios[i]
                flags = dict(success=int(base.targets_reached[i].item()),
                             collision=int(not base.in_vessel[i].item()),
                             out_of_bounds=int(base.out_of_bound_buffer[i].item()),
                             timeout=int(step > base.max_episode_length))
                assert any(flags.values())
                records.append(dict(delay_steps='never' if delay is None else delay,
                                    delay_seconds='' if delay is None else delay * base.dt,
                                    scenario=r['scenario'], geometry=r['geometry'],
                                    true_k=float(r['true_k']), true_ux=float(r['true_ux']),
                                    true_uy=float(r['true_uy']),
                                    switched=int(switched[i].item()), steps=step,
                                    reward=reward_sum[i].item(), **flags))
            active &= ~terminal
            if not active.any():
                break
    assert not active.any()
    assert len(records) == N
    assert len({r['scenario'] for r in records}) == N
    assert pn.count.item() == on.count.item() == 12288512
    assert not prior.training and not oracle.training
    assert not pn.training and not on.training
    for r in records:
        assert r['switched'] == int(delay is not None and r['steps'] > delay)
    if delay in (None, 0):
        mode = 'prior' if delay is None else 'oracle'
        for r in records:
            expected = refs[mode][r['geometry']]
            assert r['scenario'] == expected['scenario']
            assert r['steps'] == int(float(expected['steps'])), (mode, r, expected)
            assert all(r[f] == read_flag(expected[f]) for f in FLAGS), (mode, r, expected)
            assert math.isclose(r['reward'], float(expected['reward']), abs_tol=1e-4, rel_tol=1e-5), (mode, r, expected)
        print(f'{mode} endpoint replay: PASSED')
    return records, trace, scenarios, theta.cpu().numpy(), max_velocity_error


def main():
    torch.set_num_threads(2)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    refs = load_reference()
    all_rows = []
    summaries = []
    max_error = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for delay in DELAYS:
            rows, trace, scenarios, theta, err = run(
                delay, refs, Path(tmp), prior_trace=None if delay is None else prior_trace)
            max_error = max(max_error, err)
            if delay is None:
                prior_trace = trace
                prior_scenarios = scenarios
                prior_theta = theta
            else:
                assert [r['scenario'] for r in scenarios] == [r['scenario'] for r in prior_scenarios]
                assert np.array_equal(theta, prior_theta)
            wins = sum(r['success'] and not read_flag(refs['prior'][r['geometry']]['success']) for r in rows)
            losses = sum(not r['success'] and read_flag(refs['prior'][r['geometry']]['success']) for r in rows)
            successes = sum(r['success'] for r in rows)
            assert successes == 114 + wins - losses
            switched = sum(r['switched'] for r in rows)
            summary = dict(delay_steps='never' if delay is None else delay,
                           episodes=N, switched=switched, successes=successes,
                           success_pct=100*successes/N, rescued=wins, harmed=losses,
                           mean_steps=sum(r['steps'] for r in rows)/N)
            summaries.append(summary)
            all_rows.extend(rows)
            print(f"Delay {summary['delay_steps']}: success={successes}/{N}, "
                  f"switched={switched}, rescued={wins}, harmed={losses}, "
                  f"mean steps={summary['mean_steps']:.2f}")
    assert len(all_rows) == N * len(DELAYS)
    assert len({(r['delay_steps'], r['scenario']) for r in all_rows}) == len(all_rows)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for name, rows in [('interventions.csv', all_rows), ('delay_summary.csv', summaries)]:
        with (OUTPUT / name).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(OUTPUT / 'prior_measurements.npz',
        scenario=np.array([r['scenario'] for r in prior_scenarios]),
        geometry=np.array([r['geometry'] for r in prior_scenarios]),
        true_parameters=prior_theta, dt=np.array(.1),
        **{k: torch.stack([f[k] for f in prior_trace]).numpy()
           for k in ('angle', 'velocity', 'valid', 'done')})
    print('\nT11b DELAYED ORACLE SUMMARY')
    print('Scenarios:', N)
    print('Schedules:', len(DELAYS))
    print('Total outcomes:', len(all_rows))
    print('Endpoint replay: PASSED')
    print('Prior-prefix equivalence: PASSED')
    print('Maximum velocity error:', max_error)
    print('Output:', OUTPUT)
    print('T11b DELAYED ORACLE VALIDATION PASSED')


if __name__ == '__main__':
    main()
