# Red-galaxy sample for Carlos Gutiérrez's follow-up question

Written 2026-12-29 on ipacgpu3. Open this on the Mac, where the raw images
and the full COSMOS2020 catalogue live. It asks for one more cutout build,
like the one described in `paper/gutierrez_nir_sample.md`.

## Why

Carlos's second message (2026-12-29) asks whether the weaker result for
galaxies fainter than F814W = 25 is simply their lower NISP S/N, and
suggests comparing the two populations at the same S/N, especially very red
galaxies that are faint in the optical but still bright in NISP.

Done on ipacgpu3 with the first sample (`supernisp_nir_selected_v1`):

- The frozen ResNet and the v03 shape measurements ran on all 9281 stamps.
- At matched NISP S/N the optically faint galaxies behave like the bright
  ones. The falling slope is also seen for F814W < 25 galaxies at S/N < 5.
- The comparison is thin where it matters. The first sample has 89
  F814W >= 25 galaxies in the common fixed-moment sample at S/N 5 to 10, and
  40 "faint" galaxies at S/N >= 10, of which 39 have no F814W value at all.
  With HSC i as the optical band, only 5 galaxies have i >= 25 and S/N >= 5.

The first sample used only the validation and test blocks (about 22% of the
field) and kept the `FLUX_RADIUS > 4` size cut. This build lifts both.

## What to build

Script: `code/build_red_selected_sample.py` (new, written on ipacgpu3 and
**not yet run**: the catalogue and raw images are not on that machine). It
imports `build_nir_selected_sample.py` unchanged and replaces only the
selection, so extraction, quality cuts, image assignment and normalisation
are identical to the first build.

Selection (a superset; final cuts are applied in the analysis):

- `lp_type == 0`, `FLUX_RADIUS < 500`, no lower size limit.
- Any of UVISTA Y, J, H `MAG_AUTO` < 24.
- Optically faint: F814W >= 25, or HSC i >= 24.5, or neither band measured.
- No photometric-redshift limit.
- All spatial blocks, training blocks included, buffer not required.

New columns in `objects.csv`:

| Column | Meaning |
|---|---|
| `inside_buffer` | Inside the 10 arcsec block buffer |
| `published_split` | `train`, `validation`, `test`, or `none` if not in the published sample |
| `nearest_train_arcsec` | Distance to the nearest published training galaxy (itself excluded) |

Because training blocks are included, pixels of a stamp may have been seen in
training as part of a neighbour's stamp. A training stamp is 12.3 arcsec
wide. The analysis will report results with and without a distance cut.

## Steps on the Mac

Run from the repo root after `git pull`.

1. Count candidates, without cutting anything (about a minute):

   ```bash
   cd code
   python build_red_selected_sample.py --output ../data/ready/unused --count-only
   ```

   Expectation from the public catalogue on IRSA: roughly 200 candidates with
   both F814W and HSC i at 25 or fainter and Y < 23.6, and several thousand
   candidates in total. If the total is above about 30 000, stop and tell
   Shoubaneh before building.

2. Pilot of 300 candidates:

   ```bash
   python build_red_selected_sample.py --limit 300 \
       --output ../data/ready/supernisp_red_selected_pilot
   ```

   Check that it finishes, that `objects.csv` has the three new columns, and
   that the stamps look sensible. Delete the pilot folder afterwards.

3. Full build:

   ```bash
   python build_red_selected_sample.py \
       --output ../data/ready/supernisp_red_selected_v1
   ```

   The script refuses to overwrite an existing folder, writes
   `manifest.json` and `SHA256SUMS`, and prints the counts at the end.

4. Checks before copying:

   - No non-finite values in `sample.h5`.
   - Any galaxy that is also in `supernisp_nir_selected_v1` has identical
     stamps here.
   - `published_split == 'train'` rows, if any, are flagged and counted (they
     can only enter through the HSC i condition).

5. Copy to ipacgpu3 (the Mac's rsync has no `--mkpath`; the folder exists
   already from the first transfer):

   ```bash
   cd ..
   rsync -avP data/ready/supernisp_red_selected_v1 \
       ipacgpu3:/home/shemmati/Work/Projects/superNISP/data/ready/
   ```

6. On ipacgpu3:

   ```bash
   cd /home/shemmati/Work/Projects/superNISP/data/ready/supernisp_red_selected_v1
   sha256sum -c SHA256SUMS
   ```

## If the script fails

It has only been compile-checked. The likely trouble spots are in
`select()`: column names in the catalogue, and the published sample's
`objects.csv` being read from `data/ready/supernisp_nir_y_f115w_v1/` (the
same path the first build used). Fix the script on the Mac, commit the fix,
and note what changed at the end of this file.

## What happens next on ipacgpu3

1. Run the frozen ResNet and the v03 shape measurements on the new stamps
   (`code/evaluate_nir_selected.py`, pointed at the new folder).
2. Compute the NISP S/N as in Fig. 8 and repeat the matched-S/N comparison
   (`code/analyze_nir_snr_matched.py`), with the validation and test F814W < 25
   galaxies as the bright reference.
3. Report optically faint galaxies at S/N 5 to 10 and above 10, for three
   definitions (F814W >= 25, HSC i >= 25, both), with and without
   `nearest_train_arcsec > 12.3` and with and without `FLUX_RADIUS > 4`.

## Expected yield

Rough, from catalogue counts over the whole field before the image-quality
rejection (which removed about 60% of candidates in the first build): 50 to
80 galaxies with both optical bands at 25 or fainter at S/N >= 5, and about
10 at S/N >= 10. The S/N 5 to 10 comparison should become firm; a separate
high-S/N result probably will not.
