"""Validation shapes without the full-aperture requirement (cached_shapes_v03, shape_snr_v03).

CPU only, cached reconstructions, no inference. Produces bundles with the same
layout as v02 so that notebooks 07 and 08 read them unchanged, plus a summary
of every number quoted in the manuscript.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from analyze_spatial_spectra import ROOT, sha
from add_native_shape_comparison import native_gains
from analyze_shape_snr import LABELS
from cached_shape_comparison import summarize
from relaxed_shapes import measure, support_masks, theil_sen
from robust_shape_measurements import HSM_REASONS
from shape_diagnostics import REASONS

LEARNED = ['diffusion', 'diffusion_mean3', 'legacy', 'direct5']
METHODS = ['native', 'bilinear', 'bicubic', *LEARNED]
PIX = 0.06
RULE = ('Invalid pixels are excluded from the sums; no full-aperture requirement. JWST and learned reconstructions '
        'use the JWST validity mask, native NISP its own mask, interpolations their strict input support and the JWST mask.')


def block_draws(blocks, repeats, seed):
    labels, inverse = np.unique(blocks, return_inverse=True)
    members = [np.where(inverse == b)[0] for b in range(len(labels))]
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        yield np.concatenate([members[b] for b in rng.integers(len(labels), size=len(labels))])


def main(args):
    inputs = ROOT/'paper_figures/inputs'
    bundle, snr_bundle = inputs/'cached_shapes_v03.json', inputs/'shape_snr_v03.json'
    for path in [bundle, snr_bundle]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(path)
    bench_path = inputs/'model_benchmark_v03.json'
    bench = json.loads(bench_path.read_text())
    cache = ROOT/bench['prediction_cache']['path']
    assert sha(cache) == bench['prediction_cache']['sha256']
    ids, rows, blocks = np.asarray(bench['object_ids']), np.asarray(bench['rows']), np.asarray(bench['blocks'])
    n = len(ids)
    old = dict(np.load(inputs/'cached_shapes_v02.npz'))
    old_snr = dict(np.load(inputs/'shape_snr_v02.npz'))
    assert np.array_equal(old['object_ids'], ids) and np.array_equal(old_snr['rows'], rows)

    order = np.argsort(rows)
    nisp_valid = np.empty((n, 41, 41), bool); jwst_valid = np.empty((n, 205, 205), bool); native = np.empty((n, 41, 41))
    with h5py.File(args.data/'sample.h5', 'r') as f:
        assert np.array_equal(f['validation_indices'][:], rows)
        rr = rows[order]
        assert np.array_equal(f['object_id'][rr], ids[order])
        nisp_valid[order] = f['nisp_valid'][rr].astype(bool)
        jwst_valid[order] = f['jwst_valid'][rr].astype(bool)
        native[order] = ((f['nisp'][rr].astype(np.float64) - f['nisp_background'][rr][:, None, None])
                         * (1.e-12 / f['nisp_pixel_sr'][rr][:, None, None]))
    crop = slice(50, 155)
    jv = jwst_valid[:, crop, crop]
    support = {k: v[:, crop, crop] & jv for k, v in support_masks(nisp_valid).items()}
    masks = {'target': jv, **{m: jv for m in LEARNED}, **support}
    with h5py.File(cache) as f:
        assert f.attrs['complete'] and np.array_equal(f['object_ids'][:], ids)
        images = {m: f[m][:].astype(np.float64) for m in ['target', 'bilinear', 'bicubic', *LEARNED]}

    data = {'fixed': {}, 'adaptive': {}}
    for case in data:
        for m in ['target', 'bilinear', 'bicubic', *LEARNED]:
            data[case][m] = measure(images[m], masks[m], adaptive=case == 'adaptive')
            print(case, m, int(data[case][m]['good'].sum()), flush=True)
        data[case]['native'] = measure(native[:, 10:31, 10:31], nisp_valid[:, 10:31, 10:31], step=5., adaptive=case == 'adaptive')
        print(case, 'native', int(data[case]['native']['good'].sum()), flush=True)
        data[case] = {m: data[case][m] for m in ['target', *METHODS]}

    # Consistency with v02 where the old rule accepted the measurement.
    for m in ['target', 'native', 'legacy']:
        keep = old[f'fixed__{m}__good']
        assert data['fixed'][m]['good'][keep].all()
        np.testing.assert_allclose(data['fixed'][m]['e'][keep], old[f'fixed__{m}__e'][keep], rtol=1e-6, atol=1e-8)

    arrays = dict(object_ids=ids, blocks=blocks)
    for case, methods in data.items():
        for m, values in methods.items():
            for k, v in values.items():
                arrays[f'{case}__{m}__{k}'] = v
    global_common = np.logical_and.reduce([v['good'] for methods in data.values() for v in methods.values()])
    arrays['global_common'] = global_common
    summaries, matched, gains = {}, {}, {}
    for case in data:
        reasons = REASONS if case == 'fixed' else HSM_REASONS
        summaries[case] = summarize(data[case], blocks, ids, METHODS, reasons)
        matched[case] = summarize(data[case], blocks, ids, METHODS, reasons, selection=global_common)
        common = np.logical_and.reduce([v['good'] for v in data[case].values()])
        gains[case] = native_gains(data[case], common, blocks, METHODS)
    arrays_path = bundle.with_suffix('.npz')
    np.savez_compressed(arrays_path, **arrays)
    report = dict(complete=True, local_only=True, split='validation', version='v03', rule=RULE,
        population='All 2118 frozen validation objects attempted. Per-estimator intersection of accepted JWST, native NISP, and all six cached methods.',
        fixed='Signed Gaussian-weighted moments: sigma 10 target pixels, aperture radius 25, fixed centre. Accepted when the weighted flux is positive and the second-moment matrix is positive definite.',
        adaptive='GalSim HSM adaptive moments on 105x105 target pixels; guess sigma 10; bad pixels masked; maximum centroid displacement 10 target pixels. No PSF correction.',
        summary='Component RMSE sqrt(mean_over_objects((delta_e1**2+delta_e2**2)/2)).',
        bootstrap='2000 paired spatial-block draws, seed 20261017.',
        gain='100*(1-RMSE_method/RMSE_native), on identical objects; paired spatial-block 95% intervals with 2000 draws, seed 20261017.',
        methods=METHODS, object_ids=ids.tolist(), blocks=blocks.tolist(), summaries=summaries,
        cross_estimator_common=matched, cross_estimator_objects=int(global_common.sum()), native_comparison=gains,
        arrays_path=str(arrays_path.relative_to(ROOT)), arrays_sha256=sha(arrays_path),
        inputs={str(p.relative_to(ROOT)): sha(p) for p in [bench_path, cache]}, data_directory=str(args.data.resolve()),
        source_hashes={name: sha(ROOT/'code'/name) for name in ['analyze_relaxed_shapes.py', 'relaxed_shapes.py',
            'shape_diagnostics.py', 'robust_shape_measurements.py', 'cached_shape_comparison.py', 'add_native_shape_comparison.py']})
    bundle.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    # ---- S/N bins (inputs unchanged, so the v02 proxy and bins are reused) ----
    snr, bins = old_snr['snr_proxy'], old_snr['bin_index']
    results, joint_results, common_masks = {}, {}, {}
    for case in data:
        reasons = REASONS if case == 'fixed' else HSM_REASONS
        good = np.logical_and.reduce([v['good'] for v in data[case].values()])
        common_masks[case] = good
        results[case], joint_results[case] = [], []
        for j, label in enumerate(LABELS):
            selected = bins == j
            record = summarize(data[case], blocks, ids, METHODS, reasons, selection=selected)
            record.update(label=label, bin_index=j, native_comparison=native_gains(data[case], good & selected, blocks, METHODS))
            results[case].append(record)
            joint = selected & global_common
            joint_results[case].append(dict(label=label, objects=int(joint.sum()), object_ids=ids[joint].tolist(),
                                            native_comparison=native_gains(data[case], joint, blocks, METHODS)))
    snr_arrays = snr_bundle.with_suffix('.npz')
    np.savez_compressed(snr_arrays, object_ids=ids, blocks=blocks, rows=rows, snr_proxy=snr, bin_index=bins,
                        **{f'{case}_common': mask for case, mask in common_masks.items()})
    old_report = json.loads((inputs/'shape_snr_v02.json').read_text())
    snr_report = dict(complete=True, version='v03', local_only=True, split='validation', rule=RULE,
        population='All 2118 validation fields attempted; within each S/N bin and estimator, the intersection of accepted JWST, native NISP and all six cached methods.',
        snr=old_report['snr'], bins=old_report['bins'], metric=old_report['metric'], uncertainty=old_report['uncertainty'],
        methods=METHODS, objects=n, excluded_snr=int(np.sum(bins < 0)), object_ids=ids.tolist(),
        summaries=results, cross_estimator_common=joint_results,
        arrays_path=str(snr_arrays.relative_to(ROOT)), arrays_sha256=sha(snr_arrays),
        shapes_path=str(bundle.relative_to(ROOT)),
        inputs={str(p.relative_to(ROOT)): sha(p) for p in [bundle, arrays_path, inputs/'shape_snr_v02.npz']})
    snr_bundle.write_text(json.dumps(snr_report, indent=2, allow_nan=False) + '\n')

    # ---- every manuscript number ----
    out = dict(rule=RULE, objects=n)
    out['success'] = {case: {m: int(v['good'].sum()) for m, v in data[case].items()} for case in data}
    out['common'] = {case: int(common_masks[case].sum()) for case in data}
    out['masked_pixel_objects'] = {m: int(data['fixed'][m]['flags'][:, 1].sum()) for m in ['target', 'native', 'legacy']}
    out['fixed_rejections'] = {m: dict(rejected=int((~data['fixed'][m]['good']).sum()),
        nonpositive_flux=int(data['fixed'][m]['flags'][:, 2].sum()),
        by_snr_bin=[[int(((~data['fixed'][m]['good']) & (bins == j)).sum()), int((bins == j).sum())] for j in range(5)])
        for m in ['target', 'native', 'legacy']}
    out['headline'] = {}
    for case in data:
        good = common_masks[case]
        ref = data[case]['target']['e'][good]
        rec = {}
        for m in ['native', 'diffusion', 'legacy', 'direct5']:
            e = data[case][m]['e'][good]
            x, y = ref.ravel(), e.ravel()
            core = np.abs(x) < .5
            slope = theil_sen(x[core], y[core])
            boots = []
            for idx in block_draws(blocks[good], 500, 20261017):
                xb, yb = ref[idx].ravel(), e[idx].ravel()
                cb = np.abs(xb) < .5
                boots.append(theil_sen(xb[cb], yb[cb]))
            absolute = np.linalg.norm(e - ref, axis=1)
            component = np.abs(e - ref).ravel()
            g = gains[case][m]
            rec[m] = dict(rmse=g['rmse'][0], gain=g['reduction_percent'][0], gain_ci95=g['ci95_percent'][0],
                          slope=slope, slope_ci95=np.percentile(boots, [2.5, 97.5]).tolist(),
                          vector_abs_error_median_p68=np.percentile(absolute, [50, 68]).tolist(),
                          component_abs_error_median_p68=np.percentile(component, [50, 68]).tolist())
        out['headline'][case] = rec
    out['snr_bins'] = {case: [dict(label=r['label'], attempted=r['objects'], common=r['common_successes'],
        fraction=r['common_successes']/r['objects'],
        **{m: dict(gain=r['native_comparison'][m]['reduction_percent'][0], ci95=r['native_comparison'][m]['ci95_percent'][0])
           for m in ['diffusion', 'legacy', 'direct5']}) for r in results[case]] for case in data}
    sigma = np.where(data['adaptive']['target']['good'], data['adaptive']['target']['sigma'], np.nan) * PIX
    edges = np.nanquantile(sigma, [.25, .5, .75])
    out['size'] = dict(edges_arcsec=edges.tolist(), measured=int(np.isfinite(sigma).sum()), quartiles={}, within_snr={})
    bounds = [-np.inf, *edges, np.inf]
    for case in data:
        rows_ = []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            sel = common_masks[case] & np.isfinite(sigma) & (sigma >= lo) & (sigma < hi)
            g = native_gains(data[case], sel, blocks, METHODS)['legacy']
            rows_.append(dict(n=int(sel.sum()), gain=g['reduction_percent'][0], ci95=g['ci95_percent'][0]))
        out['size']['quartiles'][case] = rows_
        out['size']['within_snr'][case] = {}
        for lo, hi in [(5, 10), (10, 20), (20, 50), (50, np.inf)]:
            halves = []
            for a, b in [(-np.inf, edges[1]), (edges[1], np.inf)]:
                sel = common_masks[case] & np.isfinite(sigma) & (sigma >= a) & (sigma < b) & (snr >= lo) & (snr < hi)
                halves.append(dict(n=int(sel.sum()), gain=native_gains(data[case], sel, blocks, METHODS)['legacy']['reduction_percent'][0]))
            out['size']['within_snr'][case][f'{lo}-{hi}'] = halves
    path = ROOT/'paper/diagnostics/relaxed_shapes_v03.json'
    path.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT.parent/'supernisp_nir_y_f115w_v1')
    parser.add_argument('--overwrite', action='store_true')
    main(parser.parse_args())
