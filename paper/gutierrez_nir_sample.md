# Near-infrared-selected sample for Carlos Gutiérrez's first question

Written 2026-12-28 on the Mac. Read this on ipacgpu3 before running the
network. It replaces the raw-image copy described in
`paper/gutierrez_data_transfer.md`: the stamps were cut on the Mac, so only
one 1.4 GB folder needs to move, not 11.6 GB of mosaics.

## Status

- Done on the Mac: selection, stamp extraction, checks against the published
  sample.
- Not done: network inference and shape measurements. The published ResNet
  checkpoint and GalSim are on ipacgpu3 only.
- Nothing in the manuscript has changed.

## The request

Carlos asked us to apply the trained network to galaxies selected in the
near-infrared, with no F814W limit, because the F814W < 25 cut removes the
optically faint galaxies that near-infrared shapes are meant to recover.

## The package

`data/ready/supernisp_nir_selected_v1/` (git-ignored), same format as
`supernisp_nir_y_f115w_v1`, so `PairedSample` and the existing evaluation
code read it unchanged.

| File | Content |
|---|---|
| `sample.h5` | 9281 NISP/JWST stamp pairs: 3851 in validation blocks, 5430 in test blocks, none in training blocks |
| `objects.csv` | One row per stamp, with COSMOS2020 columns (F814W, HSC i/z/y, UVISTA Y/J/H/Ks, sizes, redshifts, mass, rest-frame magnitudes) |
| `candidates.csv`, `rejected.csv` | All 23 576 candidates, and the rejected ones with reasons |
| `normalization.json` | Copied verbatim from the published package; nothing refit |
| `manifest.json`, `SHA256SUMS` | Selection, counts, checksums |

Built by `code/build_nir_selected_sample.py`, which reuses the extraction
functions of `code/build_training_sample.py` unchanged.

## Selection

This is deliberately a superset. The final near-infrared cut is applied in
the analysis from `objects.csv`.

- `lp_type == 0` and `4 < FLUX_RADIUS < 500`, as in the published sample.
- Any of UVISTA Y, J, H `MAG_AUTO` < 25.
- No F814W limit and no photometric-redshift limit.
- Validation and test spatial blocks only, inside the 10 arcsec buffer.
  Training blocks are excluded so that no pixel in these stamps was seen
  during training, even as a neighbour of a training galaxy.
- Quality cuts unchanged (95% coverage, valid central region).

Image assignment: a galaxy in the published candidate list keeps its original
NISP stack and JWST mosaic. Any other galaxy first tries the pair of its
nearest published candidate, then other images that contain it; 9024 of 9281
used the first pair.

## Checks made

- All 4989 galaxies that are also in the published validation and test
  samples have bit-identical image, RMS, flag and mask arrays here, and the
  same split. Per-stamp scalars agree to better than 1 part in 10^9.
- 4989 of the 4994 published validation and test galaxies are present. The
  other five have all of Y, J and H fainter than 25 or missing, so they are
  not near-infrared selected.
- No stamp from a training block. All arrays finite.
- A 300-galaxy pilot ran before the full build.

## Who is in it

Counts of accepted stamps, by F814W class:

| Cut applied in analysis | Total | F814W < 25 | F814W >= 25 | No F814W value |
|---|---|---|---|---|
| Superset (any of Y, J, H < 25) | 9281 | 5280 | 3337 | 664 |
| UVISTA Y < 24.5 | 6531 | 5055 | 1200 | 276 |
| UVISTA Y < 24 | 5323 | 4531 | 585 | 207 |
| UVISTA H < 24 | 6336 | 4855 | 1177 | 304 |

Medians for UVISTA Y < 24.5:

| Class | UVISTA Y | F814W | FLUX_RADIUS | log stellar mass |
|---|---|---|---|---|
| F814W < 25 | 22.77 | 23.62 | 4.79 | 9.57 |
| F814W >= 25 | 24.01 | 25.51 | 5.37 | 9.10 |
| No F814W value | 23.24 | none | 6.58 | 9.32 |

Two things to keep in mind:

- "No F814W value" is not the same as optically faint. These have a median
  HSC i near 24, so most are probably outside the ACS coverage or masked.
  Report them separately, or classify them with HSC i.
- 567 galaxies in the superset have `ez_z_phot >= 3` (234 at Y < 24.5). The
  published sample excluded them.

## Proposed analysis (fix before looking at shape results)

1. Primary near-infrared selection: UVISTA Y `MAG_AUTO` < 24.5. Reason: Y is
   the band closest to NISP Y, and 24.5 is the Euclid Wide Survey 5 sigma
   point-source depth quoted in the paper. This is a proposal, not yet agreed.
2. Run the frozen published ResNet (epoch 49 of the full run) on all 9281
   stamps. No retraining, no new normalization.
3. Measure shapes with the current settings (the v03 measurements without the
   full-aperture cut) on JWST, native NISP and ResNet.
4. Report separately for F814W < 25, F814W >= 25 and no F814W value: number
   of galaxies, fraction with usable shapes in each image, and RMSE reduction
   relative to native NISP with the same bootstrap as the paper.
5. Consistency check: the F814W < 25 galaxies that are in the published
   validation and test samples must reproduce the published numbers.
6. Say in any text that the F814W >= 25 galaxies are outside the population
   the network was trained on, and that `FLUX_RADIUS > 4` still excludes
   compact galaxies.

## Copying to ipacgpu3

Run on the Mac from the repo root. The Mac's rsync has no `--mkpath`, so make
the folder first.

```bash
ssh ipacgpu3 mkdir -p /home/shemmati/Work/Projects/superNISP/data/ready
rsync -avP data/ready/supernisp_nir_selected_v1 \
    ipacgpu3:/home/shemmati/Work/Projects/superNISP/data/ready/
```

Then on ipacgpu3:

```bash
cd /home/shemmati/Work/Projects/superNISP/data/ready/supernisp_nir_selected_v1
sha256sum -c SHA256SUMS
```

If the package should sit next to the published one instead
(`/home/shemmati/Work/Projects/supernisp_nir_y_f115w_v1`), change the
destination; nothing inside the package depends on its location.

## Carlos's second question

How many of the gained galaxies have no reliable VIS shape cannot be answered
yet. The Euclid VIS shear catalogues are not in DR1-Foundation (released
12 November 2026); they are scheduled for the complete DR1 on 16 June 2027.
Decision on 2026-12-28: tell Carlos it is a good question, add one sentence
to the paper, and wait for the release and the official Euclid Consortium
checks. The properties of the gained galaxies (magnitudes, colours, redshift,
size, mass) can be reported now from `objects.csv`.
