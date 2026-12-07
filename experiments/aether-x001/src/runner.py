"""AETHER-X001 experiment runner. Produces one JSON per run config+seed."""
from __future__ import annotations

import argparse, json, os, time, sys, hashlib
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import torch

torch.set_num_threads(1)

from tasks import make_task, sample_programs_mixed
from systems import NeuralSystem
from models import JointModel, LinearAdapter, MLPAdapter, LearnableFrame
from evaluate import build_testset, eval_system, eval_joint, joint_module_accuracy
from train import train_joint, fit_linear_adapter, fit_mlp_adapter
from latent_codecs import nearest_code, random_codebook, random_orthogonal, ring_codebook


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TaskCfg:
    name: str
    n_states: int
    n_ops: int

@dataclass
class ExpConfig:
    experiment: str          # e1, e2, e3, e4, e5, e6, e7, e8
    task: str                # perm32, affine32, cond32, reg64
    system: str              # shared, private_random, private_frame, shared_struct, joint8, joint32
    d: int
    seed: int
    # optional overrides
    steps: int | None = None
    states: int | None = None
    anchors: int | None = None
    adapter_kind: str | None = None
    quant: str | None = None
    noise: float | None = None
    snap: bool | None = None
    cover_train: int | None = None
    replace: dict | None = None


def config_id(cfg: ExpConfig) -> str:
    d = {k: v for k, v in asdict(cfg).items() if v is not None}
    s = json.dumps(d, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(s.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Testset factory (fixed held-out programs for each task)
# ---------------------------------------------------------------------------

def make_testset(task_name: str, lengths=(1,4,8,16,32,64,128), n_per_length: int = 256, seed: int = 909090) -> dict:
    task = make_task(task_name)
    return build_testset(task, lengths, n_per_length, seed)


# ---------------------------------------------------------------------------
# Experiment implementations
# ---------------------------------------------------------------------------

def run_e1(cfg: ExpConfig) -> dict:
    """E1: task and solver validation."""
    task = make_task(cfg.task)
    from tasks import validate_task
    return {'validation': validate_task(task)}


def run_e2(cfg: ExpConfig) -> dict:
    """E2: main composition grid."""
    task = make_task(cfg.task)
    testset = make_testset(cfg.task)
    system = NeuralSystem(task, cfg.system, d=cfg.d, seed=cfg.seed)
    steps = cfg.steps or 2000
    system.train(steps=steps, seed=cfg.seed)
    run_kwargs = {}
    if cfg.quant: run_kwargs['quant'] = cfg.quant
    if cfg.noise: run_kwargs['noise'] = cfg.noise
    if cfg.snap: run_kwargs['snap'] = cfg.snap
    result = eval_system(system, testset, **run_kwargs)
    mod_acc = system.module_accuracy()
    return {
        'task': cfg.task, 'system': cfg.system, 'd': cfg.d, 'seed': cfg.seed,
        'steps': steps, 'mod_acc': mod_acc, 'end_to_end': result,
        'params': system.n_params, 'params_total': system.n_params_total,
    }


def run_e3(cfg: ExpConfig) -> dict:
    """E3: adapter alignment on private codebooks."""
    task = make_task(cfg.task)
    testset = make_testset(cfg.task)
    system = NeuralSystem(task, cfg.system, d=cfg.d, seed=cfg.seed)
    system.train(steps=2000, seed=cfg.seed)
    anchors = cfg.anchors or 16
    rng = np.random.default_rng(42 + cfg.seed * 100 + anchors)
    anchor_states = np.sort(rng.permutation(task.n_states)[:anchors])
    kind = cfg.adapter_kind or 'linear'
    in_ads, out_ads = [], []
    for k in range(task.n_ops):
        if kind == 'linear':
            out_ads.append(fit_linear_adapter(system.codecs_out[k][anchor_states], system.canonical[anchor_states]))
            in_ads.append(fit_linear_adapter(system.canonical[anchor_states], system.codecs_in[k][anchor_states]))
        else:
            out_ads.append(fit_mlp_adapter(system.codecs_out[k][anchor_states], system.canonical[anchor_states], seed=k))
            in_ads.append(fit_mlp_adapter(system.canonical[anchor_states], system.codecs_in[k][anchor_states], seed=100+k))
    adapters = {'in': in_ads, 'out': out_ads, 'canonical': system.canonical}
    # held-out mapping accuracy
    ho = np.setdiff1d(np.arange(task.n_states), anchor_states)
    holdout_map = None
    if len(ho) > 0:
        accs = []
        for k in range(task.n_ops):
            with torch.no_grad():
                yo = out_ads[k](torch.tensor(system.codecs_out[k][ho], dtype=torch.float32)).numpy()
                yi = in_ads[k](torch.tensor(system.canonical[ho], dtype=torch.float32)).numpy()
            accs.append(float(np.mean(nearest_code(system.canonical, yo) == ho)))
            accs.append(float(np.mean(nearest_code(system.codecs_in[k], yi) == ho)))
        holdout_map = float(np.mean(accs))
    result = eval_system(system, testset, adapters=adapters, snap=True)
    return {
        'task': cfg.task, 'system': cfg.system, 'd': cfg.d, 'seed': cfg.seed,
        'anchors': anchors, 'adapter_kind': kind,
        'holdout_mapping': holdout_map, 'end_to_end': result,
    }


def run_e4(cfg: ExpConfig) -> dict:
    """E4: module replacement."""
    task = make_task(cfg.task)
    testset = make_testset(cfg.task)
    base_seed = cfg.seed
    # train three versions of each module with seeds 0,1,2
    versions = [NeuralSystem(task, 'shared', d=cfg.d, seed=s) for s in range(3)]
    for s in versions:
        s.train(steps=2000, seed=s.seed)
    # baseline: all version 0
    base = versions[0]
    base_res = eval_system(base, testset, snap=True)
    # replacement conditions
    replace_cfg = cfg.replace or {'how': 'same', 'count': 1}
    how, count = replace_cfg['how'], replace_cfg['count']
    if how == 'same':
        # replace with same-convention independently trained modules
        for k in range(count):
            base.modules[k] = versions[(k % 2) + 1].modules[k]
            base.codecs_in[k] = versions[(k % 2) + 1].codecs_in[k]
            base.codecs_out[k] = versions[(k % 2) + 1].codecs_out[k]
            base.repr_ids[k] = versions[(k % 2) + 1].repr_ids[k]
    elif how == 'incompatible':
        # replace with private_frame modules (no adapter)
        pf = NeuralSystem(task, 'private_frame', d=cfg.d, seed=999)
        pf.train(steps=2000, seed=999)
        for k in range(count):
            base.modules[k] = pf.modules[k]
            base.codecs_in[k] = pf.codecs_in[k]
            base.codecs_out[k] = pf.codecs_out[k]
            base.repr_ids[k] = pf.repr_ids[k]
    elif how == 'wrong_perm':
        # replace with a module trained on a different permutation
        alt2 = NeuralSystem(make_task('perm32'), 'shared', d=cfg.d, seed=888)
        alt2.train(steps=2000, seed=888)
        for k in range(count):
            base.modules[k] = alt2.modules[k]
            base.codecs_in[k] = alt2.codecs_in[k]
            base.codecs_out[k] = alt2.codecs_out[k]
            base.repr_ids[k] = alt2.repr_ids[k]
    elif how == 'partial_coverage':
        # replace with a module trained on 24/32 states
        pc = NeuralSystem(task, 'shared', d=cfg.d, seed=777)
        pc.train(steps=2000, seed=777, states=np.arange(24))
        for k in range(count):
            base.modules[k] = pc.modules[k]
            base.codecs_in[k] = pc.codecs_in[k]
            base.codecs_out[k] = pc.codecs_out[k]
            base.repr_ids[k] = pc.repr_ids[k]
    elif how == 'new_op':
        # add a 9th operation: compare joint retrain vs independent add
        pass  # reduced scope
    repl_res = eval_system(base, testset, snap=True)
    return {
        'task': cfg.task, 'd': cfg.d, 'seed': cfg.seed,
        'replace_how': how, 'replace_count': count,
        'baseline': base_res, 'replaced': repl_res,
    }


def run_e5(cfg: ExpConfig) -> dict:
    """E5: communication ablations (quant, noise, snap)."""
    task = make_task(cfg.task)
    testset = make_testset(cfg.task)
    system = NeuralSystem(task, 'shared', d=cfg.d, seed=cfg.seed)
    system.train(steps=2000, seed=cfg.seed)
    quant = cfg.quant or 'fp32'
    noise = cfg.noise or 0.0
    snap = cfg.snap or False
    res = eval_system(system, testset, quant=quant, noise=noise, snap=snap)
    # byte accounting
    from packets import payload_bytes
    pb = payload_bytes(cfg.d, quant, task.n_states)
    return {
        'task': cfg.task, 'd': cfg.d, 'seed': cfg.seed,
        'format': quant, 'noise': noise, 'snap': snap,
        'end_to_end': res, 'payload_bytes': pb,
    }


def run_e6(cfg: ExpConfig) -> dict:
    """E6: error accumulation vs local accuracy."""
    task = make_task(cfg.task)
    testset = make_testset(cfg.task)
    local_steps = cfg.steps or 2000
    states = None
    if cfg.cover_train:
        rng = np.random.default_rng(cfg.seed)
        states = np.sort(rng.permutation(task.n_states)[:cfg.cover_train])
    system = NeuralSystem(task, 'shared', d=cfg.d, seed=cfg.seed)
    system.train(steps=local_steps, seed=cfg.seed, states=states)
    res = eval_system(system, testset)
    mod = system.module_accuracy()
    return {
        'task': cfg.task, 'd': cfg.d, 'seed': cfg.seed,
        'local_steps': local_steps, 'coverage': cfg.cover_train,
        'mod_acc': mod, 'end_to_end': res,
    }


def run_e8(cfg: ExpConfig) -> dict:
    """E8: harder tasks (cond32, reg64)."""
    return run_e2(cfg)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

DISPATCH = {
    'e1': run_e1, 'e2': run_e2, 'e3': run_e3,
    'e4': run_e4, 'e5': run_e5, 'e6': run_e6,
    'e8': run_e8,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=list(DISPATCH.keys()) + ['smoke', 'all'], required=True)
    ap.add_argument('--task', default='perm32')
    ap.add_argument('--system', default='shared')
    ap.add_argument('--d', type=int, default=16)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--states', type=int, default=None)
    ap.add_argument('--anchors', type=int, default=None)
    ap.add_argument('--adapter-kind', choices=['linear', 'mlp'], default=None)
    ap.add_argument('--quant', choices=['fp32', 'int8', 'int4', 'discrete', 'header_only'], default=None)
    ap.add_argument('--noise', type=float, default=None)
    ap.add_argument('--snap', action='store_true')
    ap.add_argument('--cover-train', type=int, default=None)
    ap.add_argument('--replace-how', default=None)
    ap.add_argument('--replace-count', type=int, default=None)
    ap.add_argument('--output-dir', default='results/raw')
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.phase == 'smoke':
        task = make_task(args.task)
        ts = make_testset(args.task)
        for mode in ['shared', 'private_random', 'private_frame']:
            s = NeuralSystem(task, mode, d=args.d, seed=0)
            s.train(steps=400, seed=0)
            r = eval_system(s, ts, snap=True)
            print(mode, {k: round(v['acc'], 3) for k, v in r.items()})
        return

    for seed in args.seeds:
        cfg = ExpConfig(
            experiment=args.phase, task=args.task, system=args.system, d=args.d, seed=seed,
            steps=args.steps, states=args.states, anchors=args.anchors,
            adapter_kind=args.adapter_kind, quant=args.quant, noise=args.noise,
            snap=args.snap, cover_train=args.cover_train,
            replace={'how': args.replace_how, 'count': args.replace_count}
            if args.replace_how else None,
        )
        cid = config_id(cfg)
        out = DISPATCH[args.phase](cfg)
        out['config_id'] = cid
        out['git_commit'] = os.popen('git rev-parse HEAD').read().strip()
        out['torch_version'] = torch.__version__
        fname = f'{args.phase}_{args.task}_{args.system}_{cid}_s{seed}.json'
        path = os.path.join(args.output_dir, fname)
        with open(path, 'w') as f:
            json.dump(out, f, indent=1)
        print(f'wrote {path}')

if __name__ == '__main__':
    main()
