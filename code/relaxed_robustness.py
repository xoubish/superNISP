"""Robustness suite and held-out split evaluation without the full-aperture requirement (CPU).

Same 21 measurement variations as run_shape_robustness.py and the same split
evaluation as evaluate_split_resnet.py, with the acceptance rule of
relaxed_shapes.py. Input-noise realisations are new draws (CPU generator).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from analyze_spatial_spectra import ROOT
from paired_sample import PairedSample
from relaxed_shapes import measure, support_masks, theil_sen
from residual_baseline import EuclidToJWSTSuperResolution
from robust_shape_measurements import scenarios

METHODS = ['jwst', 'native', 'bilinear', 'bicubic', 'sr']


def gain(measurements, common, blocks, repeats, seed):
    ref = measurements['jwst']['e'][common]
    squared = {m: ((measurements[m]['e'][common] - ref)**2).mean(1) for m in ['native', 'sr']}
    labels, inverse = np.unique(blocks[common], return_inverse=True)
    sums = {m: np.bincount(inverse, weights=s, minlength=len(labels)) for m, s in squared.items()}
    draws = np.random.default_rng(seed).integers(len(labels), size=(repeats, len(labels)))
    boot = 100*(1-np.sqrt(sums['sr'][draws].sum(1)/sums['native'][draws].sum(1)))
    rmse = {m: float(np.sqrt(s.mean())) for m, s in squared.items()}
    return dict(n=int(common.sum()), rmse=rmse, gain=100*(1-rmse['sr']/rmse['native']), ci95=np.percentile(boot, [2.5, 97.5]).tolist())


def load(data, split, threads):
    torch.set_num_threads(threads)
    ds = PairedSample(data, split, 'linear')
    cat = {int(r['row']): r for r in csv.DictReader((data/'objects.csv').open())}
    ck = torch.load(ROOT/'runs/figure5-v06/legacy-best.pt', map_location='cpu', weights_only=False)
    assert ck['signature']['config']['representation'] == 'linear'
    model = EuclidToJWSTSuperResolution(head=ck['signature']['config']['head'])
    model.load_state_dict(ck['model']); model.eval()
    items = [ds[i] for i in range(len(ds))]
    x = torch.stack([it['nisp'] for it in items])
    out = dict(ds=ds, model=model, x=x, nisp_valid=torch.stack([it['nisp_valid'] for it in items]),
               rms=torch.stack([it['nisp_rms_linear'] for it in items]),
               target=ds.jwst_to_mjy_sr(torch.stack([it['jwst'] for it in items]))[:, 0].numpy(),
               jwst_valid=torch.stack([it['jwst_valid'] for it in items])[:, 0].numpy(),
               ids=np.array([it['object_id'] for it in items]), rows=[it['row'] for it in items])
    out['blocks'] = np.array([cat[r]['spatial_block'] for r in out['rows']])
    out['nisp_sky'] = np.array([float(cat[r]['nisp_sky_sigma'])*1e-12/float(cat[r]['nisp_pixel_sr']) for r in out['rows']])
    out['jwst_sky'] = np.array([float(cat[r]['jwst_sky_sigma']) for r in out['rows']])
    return out


def predict(d, x):
    with torch.inference_mode():
        return np.concatenate([d['ds'].jwst_to_mjy_sr(d['model'](x[s:s+64]))[:, 0].numpy() for s in range(0, len(x), 64)])


def image_set(d, x):
    """Images, masks and pixel steps for one input realisation."""
    scale = d['ds'].norm['nisp_scale']
    nv = d['nisp_valid'][:, 0].numpy()
    native = (x[:, 0]*scale).numpy()
    support = support_masks(nv)
    from shape_diagnostics import interpolation
    interp = {mode: interpolation(x*scale, d['nisp_valid'], mode)[0][:, 0].numpy() for mode in ['bilinear', 'bicubic']}
    jv = d['jwst_valid']
    return {'jwst': (d['target'], jv, 1.), 'sr': (predict(d, x), jv, 1.), 'native': (native, nv, 5.),
            'bilinear': (interp['bilinear'], support['bilinear'] & jv, 1.), 'bicubic': (interp['bicubic'], support['bicubic'] & jv, 1.)}


def robustness(args):
    d = load(args.data, 'validation', args.threads)
    nominal = image_set(d, d['x'])
    suite = scenarios()
    results = {}
    for name, settings in suite.items():
        options = settings.copy()
        variants = dict(nominal)
        if 'noise_seed' in options:
            seed = options.pop('noise_seed')
            noise = torch.randn(d['x'].shape, generator=torch.Generator().manual_seed(20261016+seed))
            noisy = torch.where(d['nisp_valid'], d['x'] + .25*d['rms']*noise, torch.zeros(()))
            variants = image_set(d, noisy)
        if 'background' in options:
            group, factor = options.pop('background')
            for method in (['native', 'bilinear', 'bicubic'] if group == 'nisp' else [group]):
                image, mask, step = variants[method]
                sky = d['nisp_sky'] if group == 'nisp' else d['jwst_sky']
                variants[method] = (image + (factor*sky)[:, None, None], mask, step)
        adaptive = options.pop('adaptive', False)
        results[name] = {m: measure(image, mask, step, adaptive=adaptive, **options) for m, (image, mask, step) in variants.items()}
        print(name, {m: int(v['good'].sum()) for m, v in results[name].items()}, flush=True)
    blocks = d['blocks']
    commons = {name: np.logical_and.reduce([v['good'] for v in r.values()]) for name, r in results.items()}
    everywhere = np.logical_and.reduce(list(commons.values()))
    report = dict(objects=len(blocks), global_common=int(everywhere.sum()), scenarios={})
    for name, r in results.items():
        report['scenarios'][name] = dict(success={m: int(v['good'].sum()) for m, v in r.items()},
            own=gain(r, commons[name], blocks, 1000, 20261016), everywhere=gain(r, everywhere, blocks, 1000, 20261016))
    (ROOT/'paper/diagnostics/relaxed_robustness_v03.json').write_text(json.dumps(report, indent=1) + '\n')
    np.savez_compressed(ROOT/'runs/relaxed-robustness-v03.npz', object_ids=d['ids'], blocks=blocks, global_common=everywhere,
        **{f'{n}__{m}__{k}': v[k] for n, r in results.items() for m, v in r.items() for k in ['e', 'good', 'flags']})
    for name, s in report['scenarios'].items():
        print(f"{name:22s} sr_success {s['success']['sr']:4d} own n={s['own']['n']} gain {s['own']['gain']:.1f} | everywhere gain {s['everywhere']['gain']:.1f} rmse {s['everywhere']['rmse']}")
    print('global common', report['global_common'])


def split(args):
    report = {}
    for name in ['validation', 'test']:
        d = load(args.data, name, args.threads)
        images = image_set(d, d['x'])
        blocks = d['blocks']
        record = dict(objects=len(blocks))
        for case in ['fixed', 'adaptive']:
            m = {k: measure(*images[k], adaptive=case == 'adaptive') for k in ['jwst', 'native', 'sr']}
            common = m['jwst']['good'] & m['native']['good'] & m['sr']['good']
            g = gain(m, common, blocks, 2000, 20261016)
            x, y = m['jwst']['e'][common].ravel(), m['sr']['e'][common].ravel()
            core = np.abs(x) < .5
            g.update(success={k: int(v['good'].sum()) for k, v in m.items()}, slope=theil_sen(x[core], y[core]))
            record[case] = g
            print(name, case, g, flush=True)
        report[name] = record
    (ROOT/'paper/diagnostics/relaxed_split_v03.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=['robustness', 'split'])
    p.add_argument('--data', type=Path, default=ROOT.parent/'supernisp_nir_y_f115w_v1')
    p.add_argument('--threads', type=int, default=16)
    a = p.parse_args()
    robustness(a) if a.task == 'robustness' else split(a)
