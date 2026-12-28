# Data to bring back to ipacgpu3 for Carlos Gutiérrez's request

Written 2026-12-28 on ipacgpu3. Open this on the Mac, where the original
images live.

**Update, 2026-12-28, from the Mac:** the raw-image copy below is no longer
needed. All 27 files were found on the Mac and match the checksums, and the
near-infrared-selected stamps were cut there. Copy the 1.4 GB package
described in `paper/gutierrez_nir_sample.md` instead.

## Why

Carlos asked us to apply the trained network to a sample selected in the
near-infrared, with no F814W limit. That needs new NISP and JWST cutouts, and
the raw images were never copied to ipacgpu3: only the extracted cutouts
(`supernisp_nir_y_f115w_v1/sample.h5`) are there. A search of the home
directory and `/local2` on ipacgpu3 found none of the files below.

## What to copy

27 files, 11.6 GB in total. On the build machine they sat under the repo
root in these two folders (paths as recorded in the sample's `manifest.json`).

### `data/JWST/cosmos/` — 19 COSMOS-Web F115W mosaics, 9.1 GB

| File | Size |
|---|---|
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A10_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A1_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A2_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A3_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A4_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A5_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A6_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A7_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A8_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_A9_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B10_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B2_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B3_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B4_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B5_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B6_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B7_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B8_v0_8_sci.fits` | 478 MB |
| `mosaic_nircam_f115w_COSMOS-Web_60mas_B9_v0_8_sci.fits` | 478 MB |

### `data/NISP-Y/cosmos/` — 4 NISP Y stacks and their 4 PSFs, 2.5 GB

| File | Size |
|---|---|
| `EUC_NIR_W-STK-IMAGE_Y-4907_20250423T232759.861242Z.fits.gz` | 631 MB |
| `EUC_NIR_W-STK-IMAGE_Y-4910_20250424T000156.010196Z.fits.gz` | 632 MB |
| `EUC_NIR_W-STK-IMAGE_Y-4911_20250423T231840.182094Z.fits.gz` | 632 MB |
| `EUC_NIR_W-STK-IMAGE_Y-4932_20250424T021642.305471Z.fits.gz` | 631 MB |
| `EUC_NIR_W-STK-PSF-I_Y-4907_20250423T232759.861260Z.fits.gz` | 0 MB |
| `EUC_NIR_W-STK-PSF-I_Y-4910_20250424T000156.010214Z.fits.gz` | 0 MB |
| `EUC_NIR_W-STK-PSF-I_Y-4911_20250423T231840.182112Z.fits.gz` | 0 MB |
| `EUC_NIR_W-STK-PSF-I_Y-4932_20250424T021642.305490Z.fits.gz` | 0 MB |

The NISP stack files hold the science, RMS and data-quality layers together,
so no separate RMS or flag files are needed. The four PSF files are small and
already on ipacgpu3 inside the sample package; copying them again keeps the
checksum list complete.

Not needed: `catalog/COSMOS2020_CLASSIC_R1_v2.2_p3.fits` (6 GB). The columns
we need can be read from IRSA TAP (table `cosmos2020c`), as done on
2026-12-28 for the F814W sizes.

## Where they go on ipacgpu3

```
/home/shemmati/Work/Projects/superNISP/data/JWST/cosmos/
/home/shemmati/Work/Projects/superNISP/data/NISP-Y/cosmos/
```

Both folders are git-ignored, so nothing here enters the repository.

## How to copy

Run on the Mac from the repo root (the folder that contains `data/`). If the
images are somewhere else on the Mac, change the two source paths.

```bash
rsync -avP --mkpath data/JWST/cosmos/mosaic_nircam_f115w_COSMOS-Web_60mas_*_v0_8_sci.fits \
    ipacgpu3:/home/shemmati/Work/Projects/superNISP/data/JWST/cosmos/

rsync -avP --mkpath data/NISP-Y/cosmos/EUC_NIR_W-STK-*_Y-*.fits.gz \
    ipacgpu3:/home/shemmati/Work/Projects/superNISP/data/NISP-Y/cosmos/
```

If the Mac's rsync is too old for `--mkpath`, create the folders first:

```bash
ssh ipacgpu3 mkdir -p /home/shemmati/Work/Projects/superNISP/data/JWST/cosmos \
    /home/shemmati/Work/Projects/superNISP/data/NISP-Y/cosmos
```

## How to check the copy

The checksums recorded when the sample was built are in
`paper/gutierrez_data_transfer.sha256`. On ipacgpu3:

```bash
cd /home/shemmati/Work/Projects/superNISP
sha256sum -c paper/gutierrez_data_transfer.sha256
```

All 27 lines should end in `OK`. A mismatch means the file differs from the
one the published sample was cut from.

## Also needed, if you have it

Carlos's second question is how many of the galaxies we gain have no reliable
VIS shape. That needs a Euclid VIS shear catalogue covering COSMOS (for
example the LensMC shape catalogue for the tiles of observations 4907, 4910,
4911 and 4932). None is on ipacgpu3. If you have access
to one, put it under `catalog/` on ipacgpu3; a table with ID or position,
shape measurement flags and weights is enough.

## What happens next

1. Select galaxies in the overlap region by near-infrared brightness, with no
   F814W limit (COSMOS2020 near-infrared magnitudes from IRSA).
2. Cut NISP and JWST stamps with the existing extraction code.
3. Run the frozen ResNet and the current shape measurements.
4. Report results separately for F814W above and below 25, since the fainter
   galaxies are outside the population the network was trained on.
