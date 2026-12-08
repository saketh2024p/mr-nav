"""T14c: change the dynamics inputs of a frozen oracle PPO, not its weights.
Run from the mr-nav repository. Existing training and evaluation files are read-only.
"""
import argparse
import csv
import hashlib
import math
import tempfile
from pathlib import Path

import torch
from thesis import delayed_oracle as replay
from thesis import evaluate_multiseed as multi
from thesis.adaptive_vessel_env import AdaptiveVesselEnv
from thesis.gru_adaptive_vessel_env import GRUAdaptiveVesselEnv
from thesis.dynamics_control_env import OracleVesselEnv, ConstantPriorVesselEnv
from thesis.online_gru_estimator import DEFAULT_CHECKPOINT
from thesis.train_ppo import model_fingerprint

OUTPUT = multi.ROOT / 'T14c_fixed_policy_inputs'
SEEDS = (42, 43, 44)
INPUTS = ('true', 'classical', 'gru', 'prior')
N = replay.N


def state_hash(module):
    """Include every buffer/parameter, shape and dtype, even scalar counts."""
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(repr((name, arr.shape, str(arr.dtype))).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_gru(env, config):
    assert hashlib.sha256(Path(DEFAULT_CHECKPOINT).read_bytes()).hexdigest() == config['gru_checkpoint_hash']
    assert model_fingerprint(env.estimator.model) == config['gru_state_hash']
    assert not env.estimator.model.training
    assert not any(p.requires_grad for p in env.estimator.model.parameters())


def run_condition(source, refs, gru_config, log_dir):
    # Reuse the exact validated pilot reconstruction and noise schedule.
    base, scenarios, theta = replay.make_env(refs)
    if source == 'true':
        env = OracleVesselEnv(base)
    elif source == 'prior':
        env = ConstantPriorVesselEnv(base)
    elif source == 'classical':
        env = AdaptiveVesselEnv(base)
    elif source == 'gru':
        env = GRUAdaptiveVesselEnv(base, checkpoint_path=DEFAULT_CHECKPOINT)
        verify_gru(env, gru_config)
    else:
        raise ValueError(source)
    adaptive = source in ('classical', 'gru')
    # Deliberately load oracle for EVERY input condition.
    actor, norm = replay.load_policy(env, 'oracle', log_dir / source)
    actor_hash = model_fingerprint(actor)
    normalizer_hash = state_hash(norm)
    active = torch.ones(N, dtype=torch.bool, device=base.device)
    rewards_total = torch.zeros(N, dtype=torch.float64, device=base.device)
    error_total = torch.zeros((N, 3), dtype=torch.float64, device=base.device)
    records = []
    max_velocity_error = 0.0
    prior = theta.new_tensor([1., 0., 0.]).expand_as(theta)
    initial_observation = env.get_observations()
    assert initial_observation.shape == (N, 80)
    assert torch.equal(initial_observation[:, 77:], theta if source == 'true' else prior)
    initial_raw = initial_observation[:, :77].cpu().clone()
    with torch.inference_mode():
        for step in range(1, base.max_episode_length + 2):
            obs = env.get_observations()
            assert obs.shape == (N, 80) and torch.isfinite(obs).all()
            assert torch.equal(obs[:, :77], base.get_observations())
            if adaptive:
                assert torch.all(env.estimator.count[active] == step - 1)
            elif source == 'true':
                assert torch.equal(obs[active, 77:], theta[active])
            else:
                assert torch.equal(obs[:, 77:], prior)
            # True parameters are used only for an offline diagnostic here;
            # only the 'true' wrapper passes them to the policy.
            errors = (obs[:, 77:] - theta).abs().double()
            error_total += torch.where(active[:, None], errors, 0.0)
            actions = actor.act_inference(norm(obs))
            assert torch.isfinite(actions).all()
            previous = base.pos.clone()
            torch.manual_seed(3000 + step)
            _, rewards, dones, _ = env.step(actions)
            done = dones.bool().reshape(-1)
            terminal = active & done
            valid = active & ~done
            rewards_total += torch.where(active, rewards.reshape(-1), 0.0).double()
            if adaptive:
                assert torch.all(env.estimator.count[valid] == step)
                assert torch.all(env.estimator.count[terminal] == 0)
            if valid.any():
                velocity = (base.pos - previous) / base.dt
                err = (velocity[valid] - base.vel[valid]).abs().max().item()
                assert err < 1e-4
                max_velocity_error = max(max_velocity_error, err)
            for i in terminal.nonzero(as_tuple=False).flatten().tolist():
                row = scenarios[i]
                flags = dict(success=int(base.targets_reached[i].item()),
                             collision=int(not base.in_vessel[i].item()),
                             out_of_bounds=int(base.out_of_bound_buffer[i].item()),
                             timeout=int(step > base.max_episode_length))
                assert any(flags.values())
                e = (error_total[i] / step).tolist()
                records.append(dict(input_source=source, scenario=row['scenario'],
                    **{f: row[f] for f in multi.SCENARIO_FIELDS}, steps=step,
                    reward=rewards_total[i].item(), decision_mae_k=e[0],
                    decision_mae_ux=e[1], decision_mae_uy=e[2], **flags))
            active &= ~terminal
            if not active.any():
                break
    assert not active.any() and len(records) == N
    assert len({r['scenario'] for r in records}) == N
    assert not actor.training and not norm.training
    assert norm.count.item() == 12288512
    assert model_fingerprint(actor) == actor_hash == replay.HASHES['oracle']
    assert state_hash(norm) == normalizer_hash
    if source == 'gru':
        verify_gru(env, gru_config)
    if source == 'true':
        for r in records:
            expected = refs['oracle'][r['geometry']]
            assert r['scenario'] == expected['scenario']
            assert r['steps'] == int(float(expected['steps'])), (r, expected)
            assert all(r[f] == multi.flag(expected[f]) for f in replay.FLAGS), (r, expected)
            assert math.isclose(r['reward'], float(expected['reward']), abs_tol=1e-4, rel_tol=1e-5), (r, expected)
            assert all(r[f] == 0 for f in ('decision_mae_k','decision_mae_ux','decision_mae_uy'))
    return records, actor_hash, normalizer_hash, initial_raw, max_velocity_error


def summarize(rows):
    index = {(r['input_source'], r['scenario']): r for r in rows}
    ids = {r['scenario'] for r in rows}
    assert len(ids) == N and len(index) == len(rows) == N * len(INPUTS)
    assert set(index) == {(m, s) for m in INPUTS for s in ids}
    out = []
    for m in INPUTS:
        wins = losses = successes = 0
        records = [index[m, s] for s in sorted(ids)]
        for r in records:
            b = index['true', r['scenario']]
            assert all(r[f] == b[f] for f in multi.SCENARIO_FIELDS)
            y, z = multi.flag(r['success']), multi.flag(b['success'])
            wins += y and not z
            losses += z and not y
            successes += y
        baseline = sum(multi.flag(index['true', s]['success']) for s in ids)
        assert successes == baseline + wins - losses
        out.append(dict(input_source=m, episodes=N, successes=successes,
            success_pct=100*successes/N, gained_vs_true=wins, lost_vs_true=losses,
            delta_vs_true_pp=100*(wins-losses)/N,
            mean_steps=sum(float(r['steps']) for r in records)/N,
            **{f: sum(float(r[f]) for r in records)/N for f in
               ('decision_mae_k','decision_mae_ux','decision_mae_uy')}))
    return out


def run_seed(seed, paths):
    dest = OUTPUT / f'seed_{seed}'
    if dest.exists():
        raise FileExistsError(f'{dest} exists; preserve and inspect before rerunning.')
    original = replay.SOURCE, replay.CHECKPOINTS, replay.HASHES
    try:
        replay.SOURCE = multi.REFERENCE if seed == 42 else multi.OUTPUT / f'seed_{seed}/policy_evaluation.csv'
        replay.CHECKPOINTS = {m: paths[m] for m in ('prior','oracle')}
        replay.HASHES = {m: multi.metadata(p, 'training_summary.json')['final_model_hash'] for m,p in replay.CHECKPOINTS.items()}
        refs = replay.load_reference()
        gru_config = multi.metadata(paths['gru'], 'training_config.json')
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            for source in INPUTS:
                result, actor_hash, norm_hash, initial, error = run_condition(source, refs, gru_config, Path(tmp))
                if source == 'true':
                    reference = actor_hash, norm_hash, initial
                else:
                    assert (actor_hash, norm_hash) == reference[:2]
                    assert torch.equal(initial, reference[2])
                for r in result:
                    r.update(seed=seed, policy_checkpoint=str(paths['oracle']),
                             actor_hash=actor_hash, normalizer_hash=norm_hash)
                rows.extend(result)
                print(f'Seed {seed}, inputs {source}: {sum(r["success"] for r in result)}/{N} successes; max velocity error={error}', flush=True)
        summary = summarize(rows)
        dest.mkdir(parents=True, exist_ok=False)
        write_csv(dest/'input_ablation.csv', rows)
        write_csv(dest/'input_summary.csv', summary)
        print(f'Seed {seed}: oracle endpoint, scenario, estimator count, and identical frozen actor/normalizer checks PASSED', flush=True)
    finally:
        replay.SOURCE, replay.CHECKPOINTS, replay.HASHES = original


def report():
    print('\nT14c FIXED-POLICY INPUT ABLATION SUMMARY')
    total = 0
    signature = None
    for seed in SEEDS:
        path = OUTPUT / f'seed_{seed}/input_ablation.csv'
        if not path.is_file():
            continue
        rows = read_csv(path)
        assert all(int(r['seed']) == seed for r in rows)
        for f in ('policy_checkpoint','actor_hash','normalizer_hash'):
            assert len({r[f] for r in rows}) == 1
        sig = {r['scenario']: tuple(r[f] for f in multi.SCENARIO_FIELDS) for r in rows if r['input_source']=='true'}
        if signature is None:
            signature = sig
        else:
            assert sig == signature
        summaries = summarize(rows)
        if total == 0:
            print('seed,' + ','.join(summaries[0]))
        for r in summaries:
            print(str(seed) + ',' + ','.join(str(v) for v in r.values()))
        total += len(rows)
    print('Verified outcomes:', total)
    print('Output:', OUTPUT)
    if total == N*len(INPUTS)*len(SEEDS):
        print('T14c THREE-SEED FIXED-POLICY INPUT ABLATION PASSED')
    else:
        print('T14c AVAILABLE SEED CHECKS PASSED (remaining seeds pending)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', choices=SEEDS, type=int, default=[42])
    args = parser.parse_args()
    assert len(args.seeds) == len(set(args.seeds))
    torch.set_num_threads(2)
    paths = {s: multi.checkpoints(s) for s in SEEDS}
    multi.verify_training(paths)
    ref, counts = multi.read_results(multi.REFERENCE)
    assert counts == multi.EXPECTED_42
    for seed in args.seeds:
        path = multi.REFERENCE if seed == 42 else multi.OUTPUT / f'seed_{seed}/policy_evaluation.csv'
        sig, _ = multi.read_results(path)
        assert sig == ref
        run_seed(seed, paths[seed])
    report()


if __name__ == '__main__':
    main()
