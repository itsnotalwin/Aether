"""Aggregate raw JSON results into summary tables."""
from __future__ import annotations

import json, sys, argparse
from pathlib import Path
import numpy as np


def load_raw(raw_dir: Path, phase: str) -> list[dict]:
    out = []
    for f in raw_dir.glob(f'{phase}_*.json'):
        with open(f) as fp:
            out.append(json.load(fp))
    return out


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', type=Path, default=Path(__file__).parent / '..' / 'results' / 'raw')
    ap.add_argument('--out-dir', type=Path, default=Path(__file__).parent / '..' / 'results' / 'aggregated')
    return ap.parse_args()


def main():
    args = parse_args()
    RAW = args.raw_dir.resolve()
    AGG = args.out_dir.resolve()
    AGG.mkdir(parents=True, exist_ok=True)
    print(f'RAW: {RAW}')
    print(f'AGG: {AGG}')

    for phase in ['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e8']:
        raw = load_raw(RAW, phase)
        if not raw:
            print(f'{phase}: no results')
            continue


def mean_std(xs):
    if not xs:
        return None, None
    arr = np.array(xs, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def paired_delta(xs, ys):
    if not xs or len(xs) != len(ys):
        return None
    arr = np.array(xs) - np.array(ys)
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def agg_e2(raw: list[dict]) -> dict:
    # group by (task, system, d)
    from collections import defaultdict
    groups = defaultdict(list)
    for r in raw:
        k = (r['task'], r['system'], r['d'])
        groups[k].append(r)
    out = {}
    for (task, system, d), rs in groups.items():
        seeds = sorted(r['seed'] for r in rs)
        acc_by_len = {}
        for L in [1, 4, 8, 16, 32, 64, 128]:
            vals = [r['end_to_end'][str(L)]['acc'] for r in rs]
            m, s = mean_std(vals)
            acc_by_len[str(L)] = {'mean': m, 'std': s, 'per_seed': {str(r['seed']): r['end_to_end'][str(L)]['acc'] for r in rs}}
        mod = [float(np.mean(r['mod_acc'])) for r in rs]
        m_mod, s_mod = mean_std(mod)
        out[f'{task}_{system}_d{d}'] = {
            'n_seeds': len(rs), 'seeds': seeds,
            'end_to_end': acc_by_len,
            'module_accuracy': {'mean': m_mod, 'std': s_mod, 'per_seed': dict(zip(map(str, seeds), mod))},
            'params': rs[0]['params'], 'params_total': rs[0]['params_total'],
        }
    return out


def agg_e3(raw: list[dict]) -> dict:
    from collections import defaultdict
    groups = defaultdict(list)
    for r in raw:
        k = (r['task'], r['system'], r['d'], r['anchors'], r['adapter_kind'])
        groups[k].append(r)
    out = {}
    for (task, system, d, anchors, kind), rs in groups.items():
        seeds = sorted(r['seed'] for r in rs)
        acc_by_len = {}
        for L in [1, 4, 8, 16, 32, 64, 128]:
            vals = [r['end_to_end'][str(L)]['acc'] for r in rs]
            m, s = mean_std(vals)
            acc_by_len[str(L)] = {'mean': m, 'std': s, 'per_seed': {str(r['seed']): r['end_to_end'][str(L)]['acc'] for r in rs}}
        holdout = [r['holdout_mapping'] for r in rs if r['holdout_mapping'] is not None]
        m_hold, s_hold = mean_std(holdout)
        out[f'{task}_{system}_d{d}_a{anchors}_{kind}'] = {
            'n_seeds': len(rs), 'seeds': seeds, 'anchors': anchors, 'kind': kind,
            'end_to_end': acc_by_len,
            'holdout_mapping': {'mean': m_hold, 'std': s_hold, 'per_seed': {str(r['seed']): r['holdout_mapping'] for r in rs}},
        }
    return out


def agg_e4(raw: list[dict]) -> dict:
    from collections import defaultdict
    groups = defaultdict(list)
    for r in raw:
        k = (r['task'], r['d'], r['replace_how'], r['replace_count'])
        groups[k].append(r)
    out = {}
    for (task, d, how, count), rs in groups.items():
        seeds = sorted(r['seed'] for r in rs)
        base = [r['baseline']['1']['acc'] for r in rs]  # L=1 sanity
        repl = [r['replaced']['1']['acc'] for r in rs]
        delta_m, delta_s = paired_delta(repl, base)
        out[f'{task}_d{d}_{how}_{count}'] = {
            'n_seeds': len(rs), 'seeds': seeds,
            'baseline_L1': {'mean': float(np.mean(base)), 'std': float(np.std(base, ddof=1))},
            'replaced_L1': {'mean': float(np.mean(repl)), 'std': float(np.std(repl, ddof=1))},
            'delta_L1': {'mean': delta_m, 'std': delta_s},
        }
    return out


def agg_e5(raw: list[dict]) -> dict:
    from collections import defaultdict
    groups = defaultdict(list)
    for r in raw:
        k = (r['task'], r['d'], r['format'], r['noise'], r['snap'])
        groups[k].append(r)
    out = {}
    for (task, d, fmt, noise, snap), rs in groups.items():
        seeds = sorted(r['seed'] for r in rs)
        acc_by_len = {}
        for L in [1, 4, 8, 16, 32, 64, 128]:
            vals = [r['end_to_end'][str(L)]['acc'] for r in rs]
            m, s = mean_std(vals)
            acc_by_len[str(L)] = {'mean': m, 'std': s}
        out[f'{task}_d{d}_{fmt}_n{noise}_snap{snap}'] = {
            'n_seeds': len(rs), 'seeds': seeds,
            'end_to_end': acc_by_len,
            'payload_bytes': rs[0]['payload_bytes'],
        }
    return out


def agg_e6(raw: list[dict]) -> dict:
    from collections import defaultdict
    groups = defaultdict(list)
    for r in raw:
        k = (r['task'], r['d'], r['local_steps'], r['coverage'])
        groups[k].append(r)
    out = {}
    for (task, d, steps, cov), rs in groups.items():
        seeds = sorted(r['seed'] for r in rs)
        acc_by_len = {}
        for L in [1, 4, 8, 16, 32, 64, 128]:
            vals = [r['end_to_end'][str(L)]['acc'] for r in rs]
            m, s = mean_std(vals)
            acc_by_len[str(L)] = {'mean': m, 'std': s}
        mod = [float(np.mean(r['mod_acc'])) for r in rs]
        m_mod, s_mod = mean_std(mod)
        out[f'{task}_d{d}_ls{steps}_cov{cov}'] = {
            'n_seeds': len(rs), 'seeds': seeds,
            'local_steps': steps, 'coverage': cov,
            'end_to_end': acc_by_len,
            'module_accuracy': {'mean': m_mod, 'std': s_mod},
        }
    return out


def agg_e8(raw: list[dict]) -> dict:
    # E8 uses same schema as E2 but with detailed mod_acc/end_to_end dicts (joint8)
    # or list format (private_random, shared)
    from collections import defaultdict
    groups = defaultdict(list)
    for r in raw:
        k = (r['task'], r['system'], r['d'])
        groups[k].append(r)
    out = {}
    for (task, system, d), rs in groups.items():
        seeds = sorted(r['seed'] for r in rs)
        acc_by_len = {}
        for L in [1, 4, 8, 16, 32, 64, 128]:
            vals = [r['end_to_end'][str(L)]['acc'] for r in rs]
            m, s = mean_std(vals)
            acc_by_len[str(L)] = {'mean': m, 'std': s, 'per_seed': {str(r['seed']): r['end_to_end'][str(L)]['acc'] for r in rs}}
        # mod_acc can be dict (joint8) or list (private_random, shared)
        mod_accs = []
        for r in rs:
            ma = r['mod_acc']
            if isinstance(ma, dict):
                # average module accuracy across all lengths
                vals = [v['acc'] for v in ma.values()]
                mod_accs.append(float(np.mean(vals)))
            else:
                # list of per-hop accuracies
                mod_accs.append(float(np.mean(ma)))
        m_mod, s_mod = mean_std(mod_accs)
        out[f'{task}_{system}_d{d}'] = {
            'n_seeds': len(rs), 'seeds': seeds,
            'end_to_end': acc_by_len,
            'module_accuracy': {'mean': m_mod, 'std': s_mod, 'per_seed': dict(zip(map(str, seeds), mod_accs))},
            'params': rs[0]['params'], 'params_total': rs[0].get('params_total', rs[0]['params']),
        }
    return out


def main():
    args = parse_args()
    RAW = args.raw_dir.resolve()
    AGG = args.out_dir.resolve()
    AGG.mkdir(parents=True, exist_ok=True)
    print(f'RAW: {RAW}')
    print(f'AGG: {AGG}')

    for phase in ['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e8']:
        raw = load_raw(RAW, phase)
        if not raw:
            print(f'{phase}: no results')
            continue
        if phase == 'e2':
            agg = agg_e2(raw)
        elif phase == 'e3':
            agg = agg_e3(raw)
        elif phase == 'e4':
            agg = agg_e4(raw)
        elif phase == 'e5':
            agg = agg_e5(raw)
        elif phase == 'e6':
            agg = agg_e6(raw)
        elif phase == 'e8':
            agg = agg_e8(raw)
        else:
            agg = raw
        out_file = AGG / f'{phase}_summary.json'
        with open(out_file, 'w') as f:
            json.dump(agg, f, indent=1)
        print(f'wrote {out_file} ({len(agg)} groups)')

if __name__ == '__main__':
    main()