"""Hoekstra follow-up: fixed-moment rejection split, and shape gain against size.

CPU only, frozen cached_shapes_v02; no inference. Size bin edges are quantiles
of the size distribution alone, fixed before any gain is computed.
"""
import json
from pathlib import Path
import numpy as np

from add_native_shape_comparison import native_gains
from shape_diagnostics import REASONS

ROOT = Path(__file__).resolve().parents[1]
PIX = 0.06  # arcsec per target pixel (fixed weight sigma 10 px = 0.6 arcsec)
C = dict(np.load(ROOT/'paper_figures/inputs/cached_shapes_v02.npz'))
S = dict(np.load(ROOT/'paper_figures/inputs/shape_snr_v02.npz'))
M = dict(np.load(ROOT/'runs/validation-shapes-full50-best/measurements.npz'))
assert np.array_equal(C['object_ids'], S['object_ids']) and np.array_equal(C['object_ids'], M['object_ids'])
ids, blocks, snr = C['object_ids'], C['blocks'], S['snr_proxy']
METHODS = ['native', 'bilinear', 'bicubic', 'diffusion', 'diffusion_mean3', 'legacy', 'direct5']
NAMES = dict(target='JWST', native='native NISP', legacy='ResNet')
out = {}

# ---- A: rejection split, fixed moments -------------------------------------
A = {}
for m, name in NAMES.items():
    flags, good = C[f'fixed__{m}__flags'], C[f'fixed__{m}__good']
    assert np.array_equal(good, ~flags.any(1))
    aperture = flags[:, 1]
    flux = flags[:, 2]
    quad = flags[:, 3] | flags[:, 4] | flags[:, 5]
    physical = flux | quad
    A[name] = dict(success=int(good.sum()), rejected=int((~good).sum()),
        by_reason={r: int(flags[:, j].sum()) for j, r in enumerate(REASONS)},
        aperture_only=int((aperture & ~physical).sum()), unphysical_only=int((physical & ~aperture).sum()),
        both=int((aperture & physical).sum()),
        unphysical_any=int(physical.sum()), nonpositive_flux_any=int(flux.sum()),
        unphysical_among_complete=[int((physical & ~aperture).sum()), int((~aperture).sum())])
out['A_rejections_fixed'] = A

def frac_table(values, edges, mask_fn):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = np.isfinite(values) & (values >= lo) & (values < hi)
        rows.append(dict(range=[float(lo), float(hi)], objects=int(sel.sum()),
                         **{name: mask_fn(m, sel) for m, name in NAMES.items()}))
    return rows

def unphysical_fraction(m, sel):
    """Unphysical-moment rejections among objects with a complete aperture."""
    flags = C[f'fixed__{m}__flags']
    complete = sel & ~flags[:, 1]
    bad = complete & flags[:, 2:6].any(1)
    return [int(bad.sum()), int(complete.sum())]

jw_sigma = np.where(C['adaptive__target__good'], C['adaptive__target__sigma'], np.nan) * PIX
out['A_unphysical_vs_snr'] = frac_table(snr, [-np.inf, 5, 10, 20, 50, np.inf], unphysical_fraction)
out['A_unphysical_vs_F814W'] = frac_table(M['ACS_F814W_MAG'], [-np.inf, 22, 23, 24, 25, np.inf], unphysical_fraction)
q = np.nanquantile(jw_sigma, [0, .25, .5, .75, 1]); q[-1] = np.inf; q[0] = 0
out['A_unphysical_vs_jwst_sigma_arcsec'] = frac_table(jw_sigma, q, unphysical_fraction)
out['A_jwst_sigma_unavailable'] = {name: unphysical_fraction(m, ~np.isfinite(jw_sigma)) for m, name in NAMES.items()}

# ---- B: gain against size ---------------------------------------------------
def gains(case, common_sel):
    meas = {m: {k.split('__')[2]: v for k, v in C.items() if k.startswith(f'{case}__{m}__')}
            for m in ['target', *METHODS]}
    if common_sel.sum() < 20 or len(np.unique(blocks[common_sel])) < 2:
        return dict(n=int(common_sel.sum()))
    g = native_gains(meas, common_sel, blocks, METHODS)
    return dict(n=int(common_sel.sum()), median_snr=float(np.median(snr[common_sel])),
                native_rmse=g['native']['rmse'][0],
                **{k: dict(rmse=g[k]['rmse'][0], gain=g[k]['reduction_percent'][0], ci95=g[k]['ci95_percent'][0])
                   for k in ['legacy', 'direct5', 'bilinear']})

def size_bins(size, edges, case, extra=None):
    common = S[f'{case}_common']
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = np.isfinite(size) & (size >= lo) & (size < hi)
        if extra is not None: sel &= extra
        rows.append(dict(range=[float(lo), float(hi)], attempted=int(sel.sum()),
                         common_fraction=float((sel & common).sum()/max(sel.sum(), 1)), **gains(case, sel & common)))
    return rows

B = {}
sizes = {'jwst_adaptive_sigma_arcsec': jw_sigma, 'cosmos2020_flux_radius_pix': M['FLUX_RADIUS'].astype(float)}
for label, size in sizes.items():
    edges = np.nanquantile(size, [0, .25, .5, .75, 1]); edges[0] = -np.inf; edges[-1] = np.inf
    B[label] = dict(edges=edges[1:-1].tolist(), finite=int(np.isfinite(size).sum()))
    for case in ['fixed', 'adaptive']:
        c = S[f'{case}_common']
        B[label][case] = dict(common_with_size=int((c & np.isfinite(size)).sum()), common=int(c.sum()),
            all=gains(case, c & np.isfinite(size)), bins=size_bins(size, edges, case))
        # size split inside S/N bins (halves at the global median size)
        med = [-np.inf, float(np.nanmedian(size)), np.inf]
        B[label][case]['within_snr'] = {f'{lo}-{hi}': size_bins(size, med, case, (snr >= lo) & (snr < hi))
                                        for lo, hi in [(5, 10), (10, 20), (20, 50), (50, np.inf)]}
out['B_gain_vs_size'] = B
path = ROOT/'paper/diagnostics/hoekstra_followup_v01.json'
path.write_text(json.dumps(out, indent=1) + '\n')

# ---- print ------------------------------------------------------------------
print('A. fixed-moment rejections of 2118')
for n, a in A.items(): print(f'  {n:12s}', {k: v for k, v in a.items() if k != "by_reason"}); print('     ', a['by_reason'])
for key in ['A_unphysical_vs_snr', 'A_unphysical_vs_F814W', 'A_unphysical_vs_jwst_sigma_arcsec']:
    print(key)
    for r in out[key]:
        print('  [%7.2f,%7.2f) n=%4d ' % (*r['range'], r['objects']) + '  '.join(f"{n}: {r[n][0]}/{r[n][1]}={100*r[n][0]/max(r[n][1],1):.0f}%" for n in NAMES.values()))
print('  no JWST sigma:', out['A_jwst_sigma_unavailable'])
def show(rows):
    for r in rows:
        if 'legacy' not in r: print('   [%6.2f,%6.2f) n=%d (too few)' % (*r['range'], r['n'])); continue
        print('   [%6.2f,%6.2f) att=%4d common=%.2f n=%4d medSNR=%5.1f natRMSE=%.3f  ResNet %5.1f [%5.1f,%5.1f]  D5 %5.1f [%5.1f,%5.1f]  bilin %5.1f' % (
            *r['range'], r['attempted'], r['common_fraction'], r['n'], r['median_snr'], r['native_rmse'], r['legacy']['gain'], *r['legacy']['ci95'],
            r['direct5']['gain'], *r['direct5']['ci95'], r['bilinear']['gain']))
for label, b in B.items():
    for case in ['fixed', 'adaptive']:
        d = b[case]; print(f"B. {label} / {case}: common with size {d['common_with_size']}/{d['common']}, overall ResNet gain {d['all']['legacy']['gain']:.1f}")
        show(d['bins'])
        for k, rows in d['within_snr'].items(): print('  S/N', k); show(rows)
