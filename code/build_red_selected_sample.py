"""Build NISP-Y/F115W pairs for optically faint, near-infrared-bright galaxies.

Follow-up to build_nir_selected_sample.py for C. Gutierrez's second message
(2026-12-29): compare galaxies brighter and fainter than F814W = 25 at the
same NISP S/N. The first sample held too few optically faint galaxies at
NISP S/N >= 5, so this one uses the whole field and drops the size cut.

Selection (a superset; the analysis applies the final cuts from objects.csv):
  lp_type == 0, FLUX_RADIUS < 500 (no lower size limit),
  any of UVISTA Y, J, H MAG_AUTO < 24,
  optically faint: F814W >= 25, or HSC i >= 24.5, or neither band measured,
  no photometric-redshift limit,
  ALL spatial blocks, training blocks included, with or without the buffer.

Because training blocks are included, pixels of these stamps may have been
seen in training as part of a neighbouring training galaxy's stamp. Each
object therefore records the distance to the nearest published training
galaxy (`nearest_train_arcsec`) and whether it was itself a training galaxy
(`published_split`). A training stamp is 12.3 arcsec wide.

Extraction, quality cuts, image assignment and normalisation are those of
build_nir_selected_sample.py, which is imported unchanged.
"""
from pathlib import Path
import argparse
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

import build_nir_selected_sample as base
from build_training_sample import SPLITS, split_position

NIR_LIMIT = 24.
F814W_LIMIT = 25.
HSC_I_LIMIT = 24.5


def measured(mag):
    return np.isfinite(mag) & (mag > 0) & (mag < 40)


def plane(ra, dec):
    return np.column_stack([np.deg2rad(np.asarray(ra, float))*np.cos(np.deg2rad(2.)), np.deg2rad(np.asarray(dec, float))])


def select():
    published = pd.read_csv(base.CANDIDATES)
    accepted = pd.read_csv(base.V1/'objects.csv')
    with fits.open(base.CATALOG, memmap=True) as hdul:
        data = hdul[1].data
        missing = [c for c in base.COLUMNS if c not in set(data.columns.names)]
        if missing:
            raise KeyError(missing)
        ra, dec = base.native(data['ALPHA_J2000']), base.native(data['DELTA_J2000'])
        box = (ra >= published.ra.min()-.02) & (ra <= published.ra.max()+.02) \
            & (dec >= published.dec.min()-.02) & (dec <= published.dec.max()+.02)
        rows = np.flatnonzero(box)
        cat = pd.DataFrame({c: base.native(data[c])[rows] for c in base.COLUMNS})
    nir = (cat.UVISTA_Y_MAG_AUTO < NIR_LIMIT) | (cat.UVISTA_J_MAG_AUTO < NIR_LIMIT) | (cat.UVISTA_H_MAG_AUTO < NIR_LIMIT)
    f, i = cat.ACS_F814W_MAG.to_numpy(), cat.HSC_i_MAG_AUTO.to_numpy()
    faint = (measured(f) & (f >= F814W_LIMIT)) | (measured(i) & (i >= HSC_I_LIMIT)) | (~measured(f) & ~measured(i))
    cat = cat[(cat.lp_type == 0) & (cat.FLUX_RADIUS < 500) & nir & faint].copy()
    cat = cat.rename(columns={'ID': 'id_classic', 'ALPHA_J2000': 'ra', 'DELTA_J2000': 'dec'})
    split = [split_position(r, d) for r, d in zip(cat.ra, cat.dec)]
    cat['split'] = [SPLITS[s[0]] for s in split]
    cat['spatial_block'] = [s[1] for s in split]
    cat['inside_buffer'] = [bool(s[2]) for s in split]
    cat['in_published_candidates'] = cat.id_classic.isin(published.id_classic)
    cat['published_split'] = cat.id_classic.map(accepted.set_index('id_classic').split).fillna('none')
    xy = plane(cat.ra, cat.dec)
    distance, index = cKDTree(plane(published.ra, published.dec)).query(xy)
    cat['nearest_candidate_arcsec'] = np.rad2deg(distance) * 3600
    for key in ['nisp_image', 'jwst_image']:
        cat['first_' + key] = [Path(p).name for p in published[key].to_numpy()[index]]
    train = accepted[accepted.split == 'train']
    # k=2 so that a training galaxy does not report itself as its own neighbour
    d2, i2 = cKDTree(plane(train.ra, train.dec)).query(xy, k=2)
    own = train.id_classic.to_numpy()[i2[:, 0]] == cat.id_classic.to_numpy()
    cat['nearest_train_arcsec'] = np.rad2deg(np.where(own, d2[:, 1], d2[:, 0])) * 3600
    return cat.sort_values('id_classic').reset_index(drop=True), published


def finish(out):
    """Correct the manifest text written by the imported builder and add checksums."""
    path = out/'manifest.json'
    manifest = json.loads(path.read_text())
    objects = pd.read_csv(out/'objects.csv')
    manifest.update(
        purpose='Optically faint, near-infrared-bright galaxies over the whole field, for the matched-S/N '
                'comparison asked by C. Gutierrez (2026-12-29).',
        selection=f'lp_type==0; FLUX_RADIUS<500 (no lower limit); any of UVISTA Y, J, H MAG_AUTO<{NIR_LIMIT:g}; '
                  f'F814W>={F814W_LIMIT:g} or HSC i>={HSC_I_LIMIT:g} or neither measured; no redshift limit; '
                  'all spatial blocks including training blocks, buffer not required',
        superset_note='This is a superset. Apply the final optical, near-infrared, size and training-distance '
                      'cuts in the analysis using objects.csv.',
        published_split_counts=objects.published_split.value_counts().to_dict(),
        inside_buffer=int(objects.inside_buffer.sum()),
        farther_than_12p3_arcsec_from_training_galaxy=int((objects.nearest_train_arcsec > 12.3).sum()),
        compact_flux_radius_le_4=int((objects.FLUX_RADIUS <= 4).sum()),
        limitations=['Training blocks are included: pixels may have been seen in training as neighbours of a '
                     'training galaxy (see nearest_train_arcsec); a training stamp is 12.3 arcsec wide.',
                     'Galaxies with FLUX_RADIUS <= 4 are more compact than any training galaxy.',
                     'Galaxies with F814W >= 25 lie outside the training population.',
                     'JWST SCI-only: validity from finite nonzero pixels.',
                     'WCS registration only; different filters; no PSF deconvolution.'])
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    script = Path(__file__).resolve()
    (out/script.name).write_bytes(script.read_bytes())
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    lines = []
    for p in files:
        digest = hashlib.sha256()
        with p.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1 << 24), b''):
                digest.update(chunk)
        lines.append(f'{digest.hexdigest()}  {p.relative_to(out).as_posix()}')
    (out/'SHA256SUMS').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k: manifest[k] for k in ['candidates', 'accepted', 'split_counts', 'published_split_counts',
                                               'farther_than_12p3_arcsec_from_training_galaxy',
                                               'compact_flux_radius_le_4', 'rejection_counts']}, indent=1))


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0, help='Seeded pilot candidate count; zero builds the full sample')
    parser.add_argument('--count-only', action='store_true', help='Print the candidate counts and stop')
    args = parser.parse_args()
    if args.count_only:
        cat, _ = select()
        f, i = cat.ACS_F814W_MAG.to_numpy(), cat.HSC_i_MAG_AUTO.to_numpy()
        print(dict(candidates=len(cat), split=cat.split.value_counts().to_dict(),
                   f814w_ge25=int((measured(f) & (f >= F814W_LIMIT)).sum()), hsc_i_ge25=int((measured(i) & (i >= 25)).sum()),
                   both_ge25=int((measured(f) & (f >= 25) & measured(i) & (i >= 25)).sum()),
                   compact=int((cat.FLUX_RADIUS <= 4).sum()), was_training_galaxy=int((cat.published_split == 'train').sum())))
    else:
        base.select = select
        base.build(args)
        finish(args.output.resolve())
