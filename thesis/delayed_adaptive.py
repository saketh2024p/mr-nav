"""T11d: fixed-delay switches from prior PPO to trained adaptive PPO.
No ground-truth parameters or retrospective identification labels enter adaptive actions.
"""
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from thesis import delayed_oracle as replay
from thesis.adaptive_vessel_env import AdaptiveVesselEnv
from thesis.gru_adaptive_vessel_env import GRUAdaptiveVesselEnv
from thesis.online_gru_estimator import DEFAULT_CHECKPOINT
from thesis.dynamics_control_env import ConstantPriorVesselEnv
from thesis.train_ppo import model_fingerprint
from cfg.vessel_env_cfg import VesselEnvActorCriticCfg
from cfg.alg_cfg import PPOCfg, RunnerCfg
from alg.on_policy_runner import OnPolicyRunner

N = replay.N
ROOT = replay.ROOT
DELAYS = (0, 10, 20, 50, 100, 200, 500)
OUTPUT = ROOT / 'T11d_delayed_adaptive'
METHODS = ('classical', 'gru')
PATHS = {
    'classical': ROOT / 'T09c_classical_expanded/classical/seed_42/AdaptiveVesselEnv/20261207_24576_512_0/model_499.pt',
    'gru': ROOT / 'T09d_gru_expanded/gru/seed_42/GRUAdaptiveVesselEnv/20261207_24576_512_0/model_499.pt',
}
HASHES = {
    'classical': '3b386437e66d55ccc8b34dd30705c918e97adfe1aa335b85fa7acb2869039276',
    'gru': 'e573484a9f09676a64d0f9468450e0346bfcdc582b32670a8f96a8114671be0f',
}
FLAGS = replay.FLAGS


def read_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def index_rows(rows, fields):
    result = {tuple(r[f] for f in fields): r for r in rows}
    assert len(result) == len(rows)
    return result


def verify_outcome(row, reference):
    assert row['scenario'] == reference['scenario']
    assert row['geometry'] == reference['geometry']
    assert row['steps'] == int(float(reference['steps'])), (row, reference)
    assert all(row[f] == replay.read_flag(reference[f]) for f in FLAGS), (row, reference)
    assert math.isclose(row['reward'], float(reference['reward']), abs_tol=1e-4, rel_tol=1e-5), (row, reference)


def load_adaptive(env, mode, log_dir):
    path = PATHS[mode]
    config = json.loads((path.parent / 'training_config.json').read_text())
    assert config['mode'] == mode and config['observation_size'] == 80
    assert config['expected_transitions'] == 12288000
    if mode == 'gru':
        assert hashlib.sha256(Path(DEFAULT_CHECKPOINT).read_bytes()).hexdigest() == config['gru_checkpoint_hash']
        assert model_fingerprint(env.estimator.model) == config['gru_state_hash']
        assert not env.estimator.model.training
        assert not any(p.requires_grad for p in env.estimator.model.parameters())
    cfg = RunnerCfg()
    cfg.batch_size = N * 48
    cfg.log_dir = str(log_dir / mode)
    runner = OnPolicyRunner(env, VesselEnvActorCriticCfg(), PPOCfg(), cfg, visualize=False)
    runner.load(str(path), load_optimizer=False)
    actor, norm = runner.alg.actor_critic, runner.obs_normalizer
    actor.eval()
    norm.eval()
    assert model_fingerprint(actor) == HASHES[mode]
    assert norm.count.item() == 12288512
    return actor, norm, config


def run(mode, delay, refs, trace, scenario_order, saved_theta, log_dir):
    base, scenarios, theta = replay.make_env(refs)
    assert [r['scenario'] for r in scenarios] == scenario_order
    assert np.array_equal(theta.cpu().numpy(), saved_theta)
    prior_env = ConstantPriorVesselEnv(base)
    adaptive = (AdaptiveVesselEnv(base) if mode == 'classical'
                else GRUAdaptiveVesselEnv(base, checkpoint_path=DEFAULT_CHECKPOINT))
    prior, pn = replay.load_policy(prior_env, 'prior', log_dir)
    actor, norm, cfg = load_adaptive(adaptive, mode, log_dir)
    active = torch.ones(N, dtype=torch.bool, device=base.device)
    switched = torch.zeros_like(active)
    reward_sum = torch.zeros(N, dtype=torch.float64, device=base.device)
    switch_estimates = torch.full((N, 3), float('nan'), device=base.device)
    rows = []
    max_error = 0.0
    with torch.inference_mode():
        for step in range(1, base.max_episode_length + 2):
            use_adaptive = step - 1 >= delay
            # The estimator has processed every valid prior movement, not just post-switch movements.
            assert torch.all(adaptive.estimator.count[active] == step - 1)
            if use_adaptive:
                obs = adaptive.get_observations()
                if step - 1 == delay:
                    switched |= active
                    switch_estimates[active] = obs[active, 77:]
                actions = actor.act_inference(norm(obs))
            else:
                actions = prior.act_inference(pn(prior_env.get_observations()))
            assert torch.isfinite(actions).all()
            previous = base.pos.clone()
            torch.manual_seed(3000 + step)
            # Reuse validated wrapper for updates, including while prior policy steers.
            _, rewards, dones, _ = adaptive.step(actions)
            done = dones.bool().reshape(-1)
            terminal = active & done
            valid = active & ~done
            reward_sum += torch.where(active, rewards.reshape(-1), 0.0).double()
            velocity = (base.pos - previous) / base.dt
            if valid.any():
                error = (velocity[valid] - base.vel[valid]).abs().max().item()
                max_error = max(max_error, error)
                assert error < 1e-4
            assert torch.all(adaptive.estimator.count[terminal] == 0)
            assert torch.all(adaptive.estimator.count[valid] == step)
            if not use_adaptive:
                ref = trace[step - 1]
                for actual, key in ((active, 'active'), (terminal, 'done'), (valid, 'valid')):
                    assert torch.equal(actual.cpu(), ref[key]), (mode, delay, step, key)
                for actual, key, mask in ((actions, 'action', active), (previous, 'pos', active),
                                          (base.pos, 'next_pos', valid), (base.actions[:, 0], 'angle', valid),
                                          (velocity, 'velocity', valid)):
                    assert torch.allclose(actual.cpu()[mask.cpu()], ref[key][mask.cpu()], atol=1e-6, rtol=0), (mode, delay, step, key)
            for i in terminal.nonzero(as_tuple=False).flatten().tolist():
                s = scenarios[i]
                flags = dict(success=int(base.targets_reached[i].item()), collision=int(not base.in_vessel[i].item()),
                             out_of_bounds=int(base.out_of_bound_buffer[i].item()), timeout=int(step > base.max_episode_length))
                assert any(flags.values())
                did_switch = bool(switched[i].item())
                estimates = switch_estimates[i].cpu().tolist() if did_switch else ['', '', '']
                if did_switch:
                    assert all(math.isfinite(x) for x in estimates)
                rows.append(dict(method=mode, delay_steps=delay, delay_seconds=delay*base.dt,
                                 scenario=s['scenario'], geometry=s['geometry'], switched=int(did_switch),
                                 steps=step, reward=reward_sum[i].item(), estimated_k=estimates[0],
                                 estimated_ux=estimates[1], estimated_uy=estimates[2], **flags))
            active &= ~terminal
            if not active.any():
                break
    assert not active.any() and len(rows) == N
    assert len({r['scenario'] for r in rows}) == N
    assert pn.count.item() == norm.count.item() == 12288512
    assert not pn.training and not norm.training and not prior.training and not actor.training
    if mode == 'gru':
        assert model_fingerprint(adaptive.estimator.model) == cfg['gru_state_hash']
        assert not adaptive.estimator.model.training
        assert hashlib.sha256(Path(DEFAULT_CHECKPOINT).read_bytes()).hexdigest() == cfg['gru_checkpoint_hash']
    return rows, max_error


def main():
    torch.set_num_threads(2)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    refs = replay.load_reference()
    original = index_rows([r for r in read_rows(replay.SOURCE) if r['condition']=='randomized'], ('policy','scenario'))
    oracle = index_rows(read_rows(replay.OUTPUT / 'interventions.csv'), ('scenario','delay_steps'))
    timing = index_rows(read_rows(ROOT / 'T11c_identification_timing/identification_timing.csv'), ('scenario','method'))
    all_rows, summaries = [], []
    max_error = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        prior_rows, trace, scenarios, theta, err = replay.run(None, refs, Path(tmp))
        max_error = max(max_error, err)
        scenario_order = [r['scenario'] for r in scenarios]
        # Match saved prior trajectories from T11b exactly up to numeric tolerance.
        with np.load(replay.OUTPUT / 'prior_measurements.npz', allow_pickle=False) as z:
            assert z['scenario'].astype(str).tolist() == scenario_order
            assert np.array_equal(z['true_parameters'], theta)
            for key in ('angle','velocity','valid','done'):
                assert np.allclose(torch.stack([f[key] for f in trace]).numpy(), z[key], atol=1e-6, rtol=0), key
        baseline = {r['scenario']:r for r in prior_rows}
        assert sum(r['success'] for r in prior_rows) == 114
        assert set(oracle) == {(s,d) for s in scenario_order for d in ('never', *map(str,DELAYS))}
        assert set(timing) == {(s,m) for s in scenario_order for m in METHODS}
        for s,r in baseline.items():
            verify_outcome(r, oracle[s,'never'])
        print('Never-switch endpoint and saved measurement replay: PASSED')
        for mode in METHODS:
            for delay in DELAYS:
                rows, err = run(mode, delay, refs, trace, scenario_order, theta, Path(tmp))
                max_error = max(max_error, err)
                for r in rows:
                    s = r['scenario']
                    b = baseline[s]
                    o = oracle[s,str(delay)]
                    t = timing[s,mode]
                    assert r['switched'] == int(b['steps'] > delay) == int(o['switched'])
                    assert int(t['prior_success']) == b['success']
                    assert int(t['prior_terminal_step']) == b['steps']
                    if not r['switched']:
                        verify_outcome(r,b)
                    if delay == 0:
                        verify_outcome(r, original[mode,s])
                    confirmed = bool(t['confirmation_step']) and int(t['confirmation_step']) <= delay and bool(r['switched'])
                    r.update(prior_success=b['success'], oracle_success=int(o['success']),
                             confirmed_by_switch=int(confirmed), rescued=int(not b['success'] and r['success']),
                             harmed=int(b['success'] and not r['success']),
                             oracle_rescued=int(not b['success'] and int(o['success'])))
                success = sum(r['success'] for r in rows)
                rescued = sum(r['rescued'] for r in rows)
                harmed = sum(r['harmed'] for r in rows)
                assert success == 114 + rescued - harmed
                summary = dict(method=mode, delay_steps=delay, episodes=N, switched=sum(r['switched'] for r in rows),
                               successes=success, success_pct=100*success/N, rescued=rescued, harmed=harmed,
                               oracle_rescued=sum(r['oracle_rescued'] for r in rows),
                               both_rescued=sum(r['oracle_rescued'] and r['rescued'] for r in rows),
                               adaptive_rescued_confirmed=sum(r['rescued'] and r['confirmed_by_switch'] for r in rows),
                               mean_steps=sum(r['steps'] for r in rows)/N)
                summaries.append(summary)
                all_rows.extend(rows)
                print(f"{mode:9s} delay={delay:3d}: success={success}/{N}, switched={summary['switched']}, rescued={rescued}, harmed={harmed}, both_rescued={summary['both_rescued']}, rescued_confirmed={summary['adaptive_rescued_confirmed']}", flush=True)
    assert len(all_rows) == len(METHODS)*len(DELAYS)*N == 1792
    assert len({(r['method'], r['delay_steps'],r['scenario']) for r in all_rows}) == len(all_rows)
    scenario_summary=[]
    for mode in METHODS:
        group=[r for r in all_rows if r['method']==mode]
        failed={r['scenario'] for r in group if not r['prior_success']}
        any_rescue={r['scenario'] for r in group if r['rescued']}
        any_confirmed={r['scenario'] for r in group if r['rescued'] and r['confirmed_by_switch']}
        any_both={r['scenario'] for r in group if r['rescued'] and r['oracle_rescued']}
        any_oracle={r['scenario'] for r in group if r['oracle_rescued']}
        summary=dict(method=mode, prior_failures=len(failed), ever_adaptive_rescued=len(any_rescue),
                     ever_oracle_rescued=len(any_oracle), same_delay_both_rescued=len(any_both),
                     ever_adaptive_rescued_confirmed=len(any_confirmed))
        scenario_summary.append(summary)
        print(summary)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for name, rows in [('adaptive_interventions.csv',all_rows),('adaptive_delay_summary.csv',summaries),('adaptive_scenario_summary.csv',scenario_summary)]:
        with (OUTPUT/name).open('x', newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    print('\nT11d DELAYED ADAPTIVE SUMMARY')
    print('Adaptive intervention outcomes:',len(all_rows))
    print('Immediate adaptive endpoint replay: PASSED')
    print('Prior prefix and estimator count verification: PASSED')
    print('Frozen normalizers and GRU fingerprint: PASSED')
    print('Maximum velocity error:',max_error)
    print('Output:',OUTPUT)
    print('T11d DELAYED ADAPTIVE VALIDATION PASSED')


if __name__=='__main__':
    main()
