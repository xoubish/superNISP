"""Build NISP-Y/F115W pairs for a near-infrared-selected sample (no F814W limit).

For the test requested by C. Gutierrez (2026-12-28): apply the frozen network
to galaxies selected in the near-infrared, not in F814W.

The stamps are cut with the unchanged functions of build_training_sample.py
and stored in the same format as supernisp_nir_y_f115w_v1, with that
package's training normalization copied verbatim (nothing is refit).

Selection (deliberately a superset; the analysis applies the final cut):
  lp_type == 0, 4 < FLUX_RADIUS < 500 (as in the published sample),
  any of UVISTA Y, J, H MAG_AUTO < 25,
  no F814W limit, no photometric-redshift limit,
  validation and test spatial blocks only, inside the 10 arcsec buffer.
Training blocks are excluded so that no pixel of these stamps was seen in
training, including as a neighbour of a training galaxy.

Image assignment: a galaxy in the published candidate list keeps its
original NISP stack and JWST mosaic. Any other galaxy first tries the pair
of its nearest published candidate on the sky, then the remaining stacks and
mosaics that contain it, and keeps the first pair that passes every quality
cut. The published quality cuts are unchanged.
"""
from pathlib import Path
import argparse
import json
import shutil
import time
import warnings

import h5py
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from build_training_sample import (ROOT, SPLITS, Writer, finer_wcs, native_cutout,
                                   resample_jwst, sha256, sky_stats, split_position)

V1 = ROOT / 'data/ready/supernisp_nir_y_f115w_v1'
CATALOG = ROOT / 'catalog/COSMOS2020_CLASSIC_R1_v2.2_p3.fits'
CANDIDATES = ROOT / 'catalog/matched_cat_cosmos_2_20251124.csv'
NIR_LIMIT = 25.
COLUMNS = ['ID', 'ALPHA_J2000', 'DELTA_J2000', 'FLUX_RADIUS', 'KRON_RADIUS', 'ACS_F814W_MAG',
           'ACS_F814W_MAGERR', 'HSC_i_MAG_AUTO', 'HSC_z_MAG_AUTO', 'HSC_y_MAG_AUTO',
           'UVISTA_Y_MAG_AUTO', 'UVISTA_Y_MAGERR_AUTO', 'UVISTA_J_MAG_AUTO', 'UVISTA_J_MAGERR_AUTO',
           'UVISTA_H_MAG_AUTO', 'UVISTA_H_MAGERR_AUTO', 'UVISTA_Ks_MAG_AUTO', 'UVISTA_Ks_MAGERR_AUTO',
           'UVISTA_Y_MAG_APER3', 'UVISTA_H_MAG_APER3', 'FLAG_COMBINED', 'lp_type', 'lp_zPDF',
           'lp_mass_med', 'lp_MNUV', 'lp_MR', 'lp_MJ', 'ez_z_phot']


def native(array):
    array = np.asarray(array)
    return array.astype(array.dtype.newbyteorder('='))


def select():
    published = pd.read_csv(CANDIDATES)
    with fits.open(CATALOG, memmap=True) as hdul:
        data = hdul[1].data
        available = set(data.columns.names)
        missing = [c for c in COLUMNS if c not in available]
        if missing:
            raise KeyError(missing)
        ra, dec = native(data['ALPHA_J2000']), native(data['DELTA_J2000'])
        box = (ra >= published.ra.min()-.02) & (ra <= published.ra.max()+.02) \
            & (dec >= published.dec.min()-.02) & (dec <= published.dec.max()+.02)
        rows = np.flatnonzero(box)
        cat = pd.DataFrame({c: native(data[c])[rows] for c in COLUMNS})
    nir = (cat.UVISTA_Y_MAG_AUTO < NIR_LIMIT) | (cat.UVISTA_J_MAG_AUTO < NIR_LIMIT) | (cat.UVISTA_H_MAG_AUTO < NIR_LIMIT)
    cat = cat[(cat.lp_type == 0) & (cat.FLUX_RADIUS > 4) & (cat.FLUX_RADIUS < 500) & nir].copy()
    cat = cat.rename(columns={'ID': 'id_classic', 'ALPHA_J2000': 'ra', 'DELTA_J2000': 'dec'})
    split = [split_position(r, d) for r, d in zip(cat.ra, cat.dec)]
    cat['split'] = [SPLITS[s[0]] for s in split]
    cat['spatial_block'] = [s[1] for s in split]
    cat['inside_buffer'] = [s[2] for s in split]
    cat = cat[(cat.split != 'train') & cat.inside_buffer].drop(columns='inside_buffer')
    cat['in_published_candidates'] = cat.id_classic.isin(published.id_classic)
    # Nearest published candidate supplies the first image pair to try.
    x = np.deg2rad(published.ra.to_numpy()) * np.cos(np.deg2rad(2.))
    y = np.deg2rad(published.dec.to_numpy())
    tree = cKDTree(np.column_stack([x, y]))
    distance, index = tree.query(np.column_stack([np.deg2rad(cat.ra.to_numpy())*np.cos(np.deg2rad(2.)),
                                                  np.deg2rad(cat.dec.to_numpy())]))
    cat['nearest_candidate_arcsec'] = np.rad2deg(distance) * 3600
    for key in ['nisp_image', 'jwst_image']:
        cat['first_' + key] = [Path(p).name for p in published[key].to_numpy()[index]]
    return cat.sort_values('id_classic').reset_index(drop=True), published


def build(args):
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    catalog, published = select()
    if args.limit:
        catalog = catalog.sample(n=min(args.limit, len(catalog)), random_state=42).sort_values('id_classic')
    print(f'Candidates: {len(catalog)} ({int(catalog.in_published_candidates.sum())} in the published candidate list)', flush=True)
    out.mkdir(parents=True)
    catalog.to_csv(out / 'candidates.csv', index=False)
    cache = ROOT / 'data/sample_build_cache'
    psf_of = {Path(n).name: Path(p).name for n, p in zip(published.nisp_image, published.psf_image)}
    nisp_names = sorted(psf_of)
    jwst_names = sorted({Path(p).name for p in published.jwst_image})
    records, rejected = [], []
    start = time.monotonic()
    with h5py.File(out / 'sample.h5', 'w') as h5:
        writer = Writer(h5)
        with h5py.File(V1 / 'sample.h5', 'r') as v1:
            for key, value in v1.attrs.items():
                h5.attrs[key] = value
        h5.attrs['selection'] = 'near-infrared selected superset; see manifest.json'
        nisp, jwst = {}, {}
        for name in nisp_names:
            local = cache / name[:-3]
            if not local.exists():
                raise FileNotFoundError(f'{local}: run build_training_sample.py once to expand the stacks')
            hdul = fits.open(local, memmap=True, do_not_scale_image_data=True)
            if str(hdul['SCI'].header.get('DATAUNIT', '')).strip() != 'microJy':
                raise ValueError('Unexpected NISP science units')
            wcs = WCS(hdul['SCI'].header)
            nisp[name] = (hdul, wcs, hdul['SCI'].data.shape)
        for name in jwst_names:
            hdul = fits.open(ROOT / 'data/JWST/cosmos' / name, memmap=True)
            if hdul[0].header.get('BUNIT') != 'MJy/sr':
                raise ValueError('Unexpected JWST units')
            jwst[name] = (hdul[0].data, WCS(hdul[0].header), hdul[0].data.shape)

        def contains(images, ra, dec, margin):
            found = []
            for name, (_, wcs, shape) in images.items():
                px, py = wcs.all_world2pix(ra, dec, 0)
                if margin <= px <= shape[1]-1-margin and margin <= py <= shape[0]-1-margin:
                    found.append(name)
            return found

        for row in catalog.itertuples(index=False):
            nisp_options = contains(nisp, row.ra, row.dec, 20.5)
            jwst_options = contains(jwst, row.ra, row.dec, 0.)
            pairs = [(n, j) for n in sorted(nisp_options, key=lambda n: n != row.first_nisp_image)
                     for j in sorted(jwst_options, key=lambda j: j != row.first_jwst_image)]
            if row.in_published_candidates:
                pairs = [(row.first_nisp_image, row.first_jwst_image)]
            accepted, reasons = None, []
            for rank, (nisp_name, jwst_name) in enumerate(pairs):
                nh, nw, _ = nisp[nisp_name]
                jdata, jw, _ = jwst[jwst_name]
                try:
                    coord = nw.all_world2pix(row.ra, row.dec, 0)
                    cut, lr, rms, dq, lm = native_cutout(nh, tuple(float(v) for v in coord))
                    hr, hm = resample_jwst(jdata, jw, finer_wcs(cut.wcs))
                    if lm.mean() < .95 or hm.mean() < .95:
                        raise ValueError('coverage_below_95_percent')
                    if not lm[18:23, 18:23].all() or not hm[90:115, 90:115].all():
                        raise ValueError('invalid_central_5_nisp_pixels')
                    lb, ls = sky_stats(lr, lm)
                    hb, hs = sky_stats(hr, hm)
                except (ValueError, fits.verify.VerifyError) as error:
                    reasons.append(str(error))
                    continue
                accepted = rank
                break
            if accepted is None:
                rejected.append(dict(id_classic=row.id_classic, reason=reasons[0] if reasons else 'no_image_pair',
                                     pairs_tried=len(pairs)))
                continue
            index = writer.add(dict(nisp=np.where(lm, lr, 0), nisp_rms=np.where(lm, rms, 0), nisp_dq=dq,
                                    nisp_valid=lm, jwst=hr, jwst_valid=hm))
            x0, y0 = cut.origin_original
            cx, cy = map(float, coord)
            sky = nw.all_pix2world([[cx, cy], [cx+1, cy], [cx, cy+1]], 0)
            delta = sky[1:] - sky[0]
            delta[:, 0] = (delta[:, 0]+180) % 360 - 180
            delta[:, 0] *= np.cos(np.deg2rad(sky[0, 1]))
            record = row._asdict()
            record.pop('first_nisp_image'), record.pop('first_jwst_image')
            record.update(row=index, nisp_image=nisp_name, jwst_image=jwst_name, psf_image=psf_of[nisp_name],
                          image_pair_rank=accepted, nisp_x0=x0, nisp_y0=y0,
                          target_x_lr=float(coord[0]-x0), target_y_lr=float(coord[1]-y0),
                          nisp_pixel_sr=float(abs(np.linalg.det(delta))*(np.pi/180)**2),
                          nisp_background=lb, nisp_sky_sigma=ls, nisp_median_rms=float(np.median(rms[lm])),
                          jwst_background=hb, jwst_sky_sigma=hs,
                          nisp_valid_fraction=float(lm.mean()), jwst_valid_fraction=float(hm.mean()))
            records.append(record)
            if len(records) % 500 == 0:
                print(f'Accepted {len(records)}; rejected {len(rejected)}; elapsed {time.monotonic()-start:.0f}s', flush=True)
        writer.flush()
        table = pd.DataFrame(records)
        table.to_csv(out / 'objects.csv', index=False)
        pd.DataFrame(rejected, columns=['id_classic', 'reason', 'pairs_tried']).to_csv(out / 'rejected.csv', index=False)
        h5.create_dataset('object_id', data=table.id_classic.to_numpy(dtype='i8'))
        h5.create_dataset('split', data=table.split.map({s: i for i, s in enumerate(SPLITS)}).to_numpy(dtype='u1'))
        for name in ['nisp_pixel_sr', 'nisp_background', 'nisp_median_rms', 'jwst_background', 'jwst_sky_sigma']:
            h5.create_dataset(name, data=table[name].to_numpy(dtype='f8'))
        for name in SPLITS:
            h5.create_dataset(f'{name}_indices', data=np.flatnonzero(table.split.to_numpy() == name))
    shutil.copy2(V1 / 'normalization.json', out / 'normalization.json')
    (out / 'nisp_psf').mkdir()
    for name in sorted(set(table.psf_image)):
        shutil.copy2(V1 / 'nisp_psf' / name, out / 'nisp_psf' / name)
    for name in ['build_nir_selected_sample.py', 'build_training_sample.py', 'paired_sample.py']:
        shutil.copy2(ROOT / 'code' / name, out / name)
    manifest = dict(
        format_version='supernisp-paired-v1', build_date=time.strftime('%Y-%m-%d'), pilot=bool(args.limit),
        purpose='Near-infrared-selected test of the frozen network; no F814W limit (C. Gutierrez, 2026-12-28).',
        candidates=len(catalog), accepted=len(table), split_counts=table.split.value_counts().to_dict(),
        rejection_counts=pd.Series([r['reason'] for r in rejected]).value_counts().to_dict(),
        accepted_in_published_candidates=int(table.in_published_candidates.sum()),
        accepted_image_pair_rank=table.image_pair_rank.value_counts().sort_index().to_dict(),
        selection=f'lp_type==0; 4<FLUX_RADIUS<500; any of UVISTA Y, J, H MAG_AUTO<{NIR_LIMIT:g}; no F814W limit; '
                  'no redshift limit; validation and test spatial blocks only, inside the 10 arcsec buffer',
        superset_note='This is a superset. Apply the final near-infrared cut in the analysis using objects.csv.',
        quality='unchanged from supernisp_nir_y_f115w_v1',
        normalization='copied verbatim from supernisp_nir_y_f115w_v1 (fit on its training stamps)',
        normalization_sha256=sha256(out / 'normalization.json'),
        catalog=dict(path=str(CATALOG.relative_to(ROOT)), bytes=CATALOG.stat().st_size),
        source_images=sorted(set(table.nisp_image) | set(table.jwst_image)),
        source_checksums='paper/gutierrez_data_transfer.sha256',
        limitations=['Galaxies with F814W >= 25 or no F814W measurement lie outside the training population.',
                     'FLUX_RADIUS > 4 (COSMOS2020 detection image) is kept from the published selection; compact galaxies are excluded.',
                     'JWST SCI-only: validity from finite nonzero pixels.',
                     'WCS registration only; different filters; no PSF deconvolution.'])
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Finished {out}: {len(table)} pairs, {(out/"sample.h5").stat().st_size/1e9:.2f} GB', flush=True)


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0, help='Seeded pilot candidate count; zero builds the full sample')
    build(parser.parse_args())
