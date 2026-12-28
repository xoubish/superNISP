"""Frozen ResNet on the near-infrared-selected sample (no F814W limit).

Test requested by C. Gutierrez (2026-12-28). Uses the published checkpoint,
the published normalisation and the v03 shape measurements unchanged. Results
are reported per subsample: galaxies of the published sample, new galaxies
with F814W < 25.1, with F814W >= 25.1, and without an F814W measurement.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_spatial_spectra import ROOT
from relaxed_robustness import gain, image_set, load
from relaxed_shapes import measure, theil_sen

DATA = ROOT/'data/ready/supernisp_nir_selected_v1'
OUT = ROOT/'runs/nir-selected-v01.npz'
REPORT = ROOT/'paper/diagnostics/nir_selected_v01.json'
KEYS = ['jwst', 'native', 'sr']


def run(threads):
    store = {}
    for split in ['validation', 'test']:
        d = load(DATA, split, threads)
        images = image_set(d, d['x'])
        store[f'{split}__ids'] = d['ids']
        store[f'{split}__blocks'] = d['blocks']
        for case in ['fixed', 'adaptive']:
            for k in KEYS:
                m = measure(*images[k], adaptive=case == 'adaptive')
                store[f'{split}__{case}__{k}__e'] = m['e']
                store[f'{split}__{case}__{k}__good'] = m['good']
                print(split, case, k, int(m['good'].sum()), flush=True)
    np.savez_compressed(OUT, **store)


def summarise(m, blocks, select):
    success = {k: int((m[k]['good'] & select).sum()) for k in KEYS}
    common = m['jwst']['good'] & m['native']['good'] & m['sr']['good'] & select
    out = dict(objects=int(select.sum()), success=success,
               sr_only=int((m['jwst']['good'] & m['sr']['good'] & ~m['native']['good'] & select).sum()),
               native_only=int((m['jwst']['good'] & ~m['sr']['good'] & m['native']['good'] & select).sum()))
    if common.sum() < 30:
        return out
    out.update(gain(m, common, blocks, 2000, 20261016))
    x = m['jwst']['e'][common].ravel()
    core = np.abs(x) < .5
    if core.sum() > 12000:
        core &= np.random.default_rng(1).random(len(x)) < 12000/core.sum()
    for k in ['native', 'sr']:
        out[f'slope_{k}'] = theil_sen(x[core], m[k]['e'][common].ravel()[core])
    return out


def analyse():
    z = np.load(OUT)
    cat = pd.read_csv(DATA/'objects.csv').set_index('id_classic')
    report = {}
    for split in ['validation', 'test', 'pooled']:
        parts = ['validation', 'test'] if split == 'pooled' else [split]
        ids = np.concatenate([z[f'{p}__ids'] for p in parts])
        blocks = np.concatenate([np.char.add(p[0], z[f'{p}__blocks'].astype(str)) for p in parts])
        c = cat.loc[ids]
        f = c.ACS_F814W_MAG.to_numpy()
        has = np.isfinite(f) & (f > 0) & (f < 40)
        pub = c.in_published_candidates.to_numpy()
        nir = {b: c[f'UVISTA_{b}_MAG_AUTO'].to_numpy() for b in 'YJH'}
        groups = {'all': np.ones(len(c), bool), 'published': pub,
                  'new_f814w_lt25p1': ~pub & has & (f < 25.1), 'f814w_ge25p1': has & (f >= 25.1),
                  'no_f814w': ~has, 'outside_training_population': ~has | (f >= 25.1),
                  'Y_lt24_all': nir['Y'] < 24, 'Y_lt24_outside': (nir['Y'] < 24) & (~has | (f >= 25.1)),
                  'H_lt24_all': nir['H'] < 24, 'H_lt24_outside': (nir['H'] < 24) & (~has | (f >= 25.1)),
                  'H_lt23_outside': (nir['H'] < 23) & (~has | (f >= 25.1))}
        report[split] = {}
        for case in ['fixed', 'adaptive']:
            m = {k: dict(e=np.concatenate([z[f'{p}__{case}__{k}__e'] for p in parts]),
                         good=np.concatenate([z[f'{p}__{case}__{k}__good'] for p in parts])) for k in KEYS}
            report[split][case] = {g: summarise(m, blocks, s) for g, s in groups.items()}
            for g, r in report[split][case].items():
                tail = f"n={r['n']} rmse {r['rmse']['native']:.3f}->{r['rmse']['sr']:.3f} gain {r['gain']:.1f} [{r['ci95'][0]:.1f},{r['ci95'][1]:.1f}] slope {r['slope_native']:.2f}->{r['slope_sr']:.2f}" if 'gain' in r else ''
                print(f"{split:10s} {case:8s} {g:28s} N={r['objects']:5d} ok j/n/sr {r['success']['jwst']}/{r['success']['native']}/{r['success']['sr']} sr-only {r['sr_only']} nat-only {r['native_only']} {tail}", flush=True)
    REPORT.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=['run', 'analyse', 'all'])
    p.add_argument('--threads', type=int, default=16)
    a = p.parse_args()
    if a.task in ['run', 'all']:
        run(a.threads)
    if a.task in ['analyse', 'all']:
        analyse()
