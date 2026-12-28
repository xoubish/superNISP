"""Fixed-moment shapes with a weight matched to each galaxy's HST F814W size.

The weight width is set from a size that comes from neither NISP nor JWST:
sigma_w^2 = A*B (COSMOS2020 Classic ACS F814W second-moment axes, from IRSA
table cosmos2020c) + sigma_PSF^2 (NISP effective PSF, FWHM 0.46 arcsec). The
rule was fixed before computing any gain. Same images, masks and acceptance
rule as analyze_relaxed_shapes.py; CPU only.
"""
import json

import h5py
import numpy as np
import pandas as pd

from add_native_shape_comparison import native_gains
from analyze_spatial_spectra import ROOT
from relaxed_shapes import measure, theil_sen

PIX = 0.06
PSF_SIGMA = 0.46/2.355/PIX  # target pixels
QUANTUM = 0.5               # weight widths are rounded to half a target pixel
TRIO = ['target', 'native', 'legacy']


def main():
    C = dict(np.load(ROOT/'paper_figures/inputs/cached_shapes_v03.npz'))
    S = np.load(ROOT/'paper_figures/inputs/shape_snr_v02.npz')
    bench = json.loads((ROOT/'paper_figures/inputs/model_benchmark_v03.json').read_text())
    ids, rows, blocks, snr = C['object_ids'], S['rows'], C['blocks'], S['snr_proxy']
    n = len(ids)
    cat = pd.read_csv(ROOT/'catalog/cosmos2020c_acs_shapes_f814w_lt25p1.csv').set_index('id').reindex(ids)
    acs = np.sqrt(cat.acs_a_world.to_numpy()*cat.acs_b_world.to_numpy())*3600/PIX  # target pixels
    acs = np.where(np.isfinite(acs) & (acs > 0), acs, np.nan)
    width = np.round(np.sqrt(acs**2 + PSF_SIGMA**2)/QUANTUM)*QUANTUM
    has = np.isfinite(width)

    order = np.argsort(rows)
    nv = np.empty((n, 41, 41), bool); jv = np.empty((n, 205, 205), bool); native = np.empty((n, 41, 41))
    with h5py.File(ROOT.parent/'supernisp_nir_y_f115w_v1/sample.h5', 'r') as f:
        rr = rows[order]
        assert np.array_equal(f['object_id'][rr], ids[order])
        nv[order] = f['nisp_valid'][rr].astype(bool); jv[order] = f['jwst_valid'][rr].astype(bool)
        native[order] = (f['nisp'][rr].astype(float)-f['nisp_background'][rr][:, None, None])*(1e-12/f['nisp_pixel_sr'][rr][:, None, None])
    with h5py.File(ROOT/bench['prediction_cache']['path']) as f:
        images = {m: f[m][:].astype(float) for m in ['target', 'legacy']}
    jvc = jv[:, 50:155, 50:155]
    sets = {'target': (images['target'], jvc, 1.), 'legacy': (images['legacy'], jvc, 1.),
            'native': (native[:, 10:31, 10:31], nv[:, 10:31, 10:31], 5.)}
    matched = {m: dict(e=np.full((n, 2), np.nan), good=np.zeros(n, bool)) for m in TRIO}
    for s in np.unique(width[has]):
        idx = np.where(width == s)[0]
        for m, (image, mask, step) in sets.items():
            r = measure(image[idx], mask[idx], step, sigma=float(s), radius=float(min(2.5*s, 50.)))
            matched[m]['e'][idx] = r['e']; matched[m]['good'][idx] = r['good']
    fixed = {m: {k: C[f'fixed__{m}__{k}'] for k in ['e', 'good']} for m in TRIO}

    def summary(meas, sel):
        common = sel & np.logical_and.reduce([meas[m]['good'] for m in TRIO])
        g = native_gains(meas, common, blocks, ['native', 'legacy'])
        x = meas['target']['e'][common].ravel(); core = np.abs(x) < .5
        return dict(attempted=int(sel.sum()), common=int(common.sum()),
            success={m: int((sel & meas[m]['good']).sum()) for m in TRIO},
            rmse={m: g[m]['rmse'][0] for m in g}, gain=g['legacy']['reduction_percent'][0], ci95=g['legacy']['ci95_percent'][0],
            slope={m: theil_sen(x[core], meas[m]['e'][common].ravel()[core]) for m in ['native', 'legacy']})

    both = has & np.logical_and.reduce([v[m]['good'] for v in (matched, fixed) for m in TRIO])
    jw = np.where(C['adaptive__target__good'], C['adaptive__target__sigma'], np.nan)
    ok = has & np.isfinite(jw)
    out = dict(rule='sigma_w^2 = A*B (ACS F814W) + sigma_PSF^2 (NISP, FWHM 0.46 arcsec); aperture radius 2.5 sigma_w; rounded to 0.5 target pixel',
        objects=n, with_acs_size=int(has.sum()),
        acs_sigma_arcsec_percentiles_5_50_95=(np.nanpercentile(acs, [5, 50, 95])*PIX).tolist(),
        weight_sigma_arcsec_percentiles_5_50_95=(np.nanpercentile(width, [5, 50, 95])*PIX).tolist(),
        acs_vs_jwst_size=dict(spearman=float(pd.Series(acs[ok]).corr(pd.Series(jw[ok]), method='spearman')),
                              median_ratio_acs_over_jwst=float(np.median(acs[ok]/jw[ok]))),
        matched=summary(matched, has), fixed_same_parent=summary(fixed, has),
        accepted_by_both=dict(matched=summary(matched, both), fixed=summary(fixed, both)), snr_bins=[])
    for label, lo, hi in [('<5', -np.inf, 5), ('5-10', 5, 10), ('10-20', 10, 20), ('20-50', 20, 50), ('>=50', 50, np.inf)]:
        sel = has & (snr >= lo) & (snr < hi)
        out['snr_bins'].append(dict(label=label, matched=summary(matched, sel), fixed=summary(fixed, sel)))
    (ROOT/'paper/diagnostics/matched_weight_f814w_v01.json').write_text(json.dumps(out, indent=1)+'\n')
    np.savez_compressed(ROOT/'runs/matched-weight-f814w-v01.npz', object_ids=ids, weight_sigma=width,
                        **{f'{m}__{k}': v for m, d in matched.items() for k, v in d.items()})
    fmt = lambda s: f"n={s['common']}/{s['attempted']} success {s['success']} gain {s['gain']:.1f} [{s['ci95'][0]:.1f},{s['ci95'][1]:.1f}] rmse {s['rmse']['native']:.3f}->{s['rmse']['legacy']:.3f} slope {s['slope']['native']:.2f}->{s['slope']['legacy']:.2f}"
    print({k: out[k] for k in ['with_acs_size', 'acs_sigma_arcsec_percentiles_5_50_95', 'weight_sigma_arcsec_percentiles_5_50_95', 'acs_vs_jwst_size']})
    print('matched          ', fmt(out['matched'])); print('fixed 0.6 arcsec ', fmt(out['fixed_same_parent']))
    print('both: matched    ', fmt(out['accepted_by_both']['matched'])); print('both: fixed      ', fmt(out['accepted_by_both']['fixed']))
    for b in out['snr_bins']:
        print(f"S/N {b['label']:6s} matched {fmt(b['matched'])}\n           fixed   {fmt(b['fixed'])}")


if __name__ == '__main__':
    main()
