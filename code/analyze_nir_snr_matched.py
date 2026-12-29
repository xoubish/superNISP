"""Optically bright versus faint galaxies at matched NISP S/N (C. Gutierrez, 2026-12-29).

Uses the measurements of evaluate_nir_selected.py and the input-only S/N of
analyze_shape_snr.py. 'bright' is F814W < 25; 'faint' is F814W >= 25 or no
F814W measurement. Validation and test regions pooled.
"""
import json

import h5py
import numpy as np
import pandas as pd

from analyze_spatial_spectra import ROOT
from analyze_shape_snr import EDGES, LABELS, bin_indices, input_snr
from relaxed_robustness import gain
from relaxed_shapes import theil_sen

DATA = ROOT/'data/ready/supernisp_nir_selected_v1'
KEYS = ['jwst', 'native', 'sr']


def snr_all():
    parts = []
    with h5py.File(DATA/'sample.h5', 'r') as f:
        ids = f['object_id'][:]
        for s in range(0, len(ids), 256):
            sl = slice(s, s+256)
            conv = (1e-12/f['nisp_pixel_sr'][sl])[:, None, None]
            image = (f['nisp'][sl].astype(float)-f['nisp_background'][sl][:, None, None])*conv
            parts.append(input_snr(image, f['nisp_rms'][sl].astype(float)*conv, f['nisp_valid'][sl].astype(bool)))
    return pd.Series(np.concatenate(parts), index=ids)


def slopes(m, idx):
    x = m['jwst']['e'][idx].ravel()
    core = np.abs(x) < .5
    if core.sum() > 10000:
        core &= np.random.default_rng(1).random(len(x)) < 10000/core.sum()
    return {k: theil_sen(x[core], m[k]['e'][idx].ravel()[core]) for k in ['native', 'sr']}


def stats(m, blocks, select):
    out = dict(n=int(select.sum()))
    if out['n'] < 25:
        return out
    g = gain(m, select, blocks, 2000, 20261016)
    out.update(gain=g['gain'], ci95=g['ci95'], rmse=g['rmse'], slope=slopes(m, np.flatnonzero(select)))
    return out


def main():
    snr = snr_all()
    z = np.load(ROOT/'runs/nir-selected-v01.npz')
    cat = pd.read_csv(DATA/'objects.csv').set_index('id_classic')
    parts = ['validation', 'test']
    ids = np.concatenate([z[f'{p}__ids'] for p in parts])
    blocks = np.concatenate([np.char.add(p[0], z[f'{p}__blocks'].astype(str)) for p in parts])
    c = cat.loc[ids]
    s = snr.loc[ids].to_numpy()
    f = c.ACS_F814W_MAG.to_numpy()
    has = np.isfinite(f) & (f > 0) & (f < 40)
    bright = has & (f < 25)
    faint = ~bright
    red = faint & (s >= 10)
    # reproduce the published validation S/N as a check
    old = np.load(ROOT/'paper_figures/inputs/shape_snr_v03.npz')
    key = [k for k in old.files if 'snr' in k.lower()][0]
    oid = old['object_ids'] if 'object_ids' in old.files else None
    if oid is not None:
        both = np.intersect1d(oid, ids)
        a = pd.Series(old[key], index=oid).loc[both].to_numpy()
        print('S/N check on', len(both), 'published validation galaxies: max abs diff', float(np.nanmax(np.abs(a-snr.loc[both].to_numpy()))))
    bins = bin_indices(s)
    report = dict(counts=dict(bright=int(bright.sum()), faint=int(faint.sum())),
                  snr_median=dict(bright=float(np.nanmedian(s[bright])), faint=float(np.nanmedian(s[faint]))),
                  faint_by_bin={LABELS[b]: int((faint & (bins == b)).sum()) for b in range(5)},
                  bright_by_bin={LABELS[b]: int((bright & (bins == b)).sum()) for b in range(5)})
    print(report)
    print('faint S/N>=10: N', int(red.sum()), 'median F814W', np.nanmedian(np.where(has, f, np.nan)[red]),
          'median H', np.nanmedian(c.UVISTA_H_MAG_AUTO.to_numpy()[red]), 'no F814W', int((red & ~has).sum()),
          'median z', np.nanmedian(c.lp_zPDF.to_numpy()[red]), 'bright S/N>=10 median z', np.nanmedian(c.lp_zPDF.to_numpy()[bright & (s >= 10)]))
    groups = {'<5': bins == 0, '5-10': bins == 1, '10-20': bins == 2, '>=20': bins >= 3, '>=10': bins >= 2}
    for case in ['fixed', 'adaptive']:
        m = {k: dict(e=np.concatenate([z[f'{p}__{case}__{k}__e'] for p in parts]),
                     good=np.concatenate([z[f'{p}__{case}__{k}__good'] for p in parts])) for k in KEYS}
        common = m['jwst']['good'] & m['native']['good'] & m['sr']['good'] & np.isfinite(s)
        rep = dict(bins={})
        for name, sel in groups.items():
            rep['bins'][name] = {}
            for pop, mask in [('bright', bright), ('faint', faint)]:
                tot = mask & sel
                r = stats(m, blocks, common & tot)
                r.update(attempted=int(tot.sum()), success={k: int((m[k]['good'] & tot).sum()) for k in KEYS})
                rep['bins'][name][pop] = r
                tail = f"gain {r['gain']:5.1f} [{r['ci95'][0]:5.1f},{r['ci95'][1]:5.1f}] rmse {r['rmse']['native']:.3f}->{r['rmse']['sr']:.3f} slope {r['slope']['native']:.2f}->{r['slope']['sr']:.2f}" if 'gain' in r else ''
                print(f"{case:8s} S/N {name:6s} {pop:6s} N={r['attempted']:5d} ok j/n/sr {r['success']['jwst']}/{r['success']['native']}/{r['success']['sr']} common {r['n']:5d} {tail}", flush=True)
        # bright galaxies resampled to the S/N distribution of the faint common sample
        fine = np.linspace(-1., 2.5, 15)
        ls = np.log10(np.clip(s, .1, 300))
        fi, bi = np.flatnonzero(common & faint), np.flatnonzero(common & bright)
        hf, hb = np.histogram(ls[fi], fine)[0], np.histogram(ls[bi], fine)[0]
        w = np.divide(hf, hb, out=np.zeros(len(hf)), where=hb > 0)[np.clip(np.digitize(ls[bi], fine)-1, 0, len(hf)-1)]
        lost = hf[hb == 0].sum()
        rng = np.random.default_rng(20261229)
        draws = []
        for _ in range(200):
            pick = rng.choice(bi, size=len(fi), p=w/w.sum())
            sq = {k: ((m[k]['e'][pick]-m['jwst']['e'][pick])**2).mean() for k in ['native', 'sr']}
            x = m['jwst']['e'][pick].ravel(); core = np.abs(x) < .5
            draws.append([100*(1-np.sqrt(sq['sr']/sq['native'])), np.sqrt(sq['native']), np.sqrt(sq['sr']),
                          theil_sen(x[core], m['native']['e'][pick].ravel()[core]), theil_sen(x[core], m['sr']['e'][pick].ravel()[core]),
                          np.median(s[pick])])
        d = np.array(draws)
        fr = stats(m, blocks, common & faint)
        rep['matched'] = dict(faint=fr, faint_median_snr=float(np.median(s[fi])), faint_in_empty_bright_bins=int(lost),
                              effective_bright=float(w.sum()**2/(w**2).sum()),
                              bright_resampled=dict(zip(['gain', 'rmse_native', 'rmse_sr', 'slope_native', 'slope_sr', 'median_snr'], np.median(d, 0).tolist())),
                              bright_resampled_p16_p84=dict(zip(['gain', 'rmse_native', 'rmse_sr', 'slope_native', 'slope_sr', 'median_snr'], np.percentile(d, [16, 84], 0).T.tolist())))
        print(case, 'MATCHED faint:', {k: fr[k] for k in ['n', 'gain', 'ci95', 'rmse', 'slope']}, 'median S/N', rep['matched']['faint_median_snr'])
        print(case, 'MATCHED bright resampled:', rep['matched']['bright_resampled'], 'p16-84', rep['matched']['bright_resampled_p16_p84'], 'n_eff', rep['matched']['effective_bright'], 'unmatched faint', lost, flush=True)
        report[case] = rep
    (ROOT/'paper/diagnostics/nir_snr_matched_v01.json').write_text(json.dumps(report, indent=1)+'\n')


if __name__ == '__main__':
    main()
