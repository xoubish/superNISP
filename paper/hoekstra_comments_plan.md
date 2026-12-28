# Henk Hoekstra's comments on the paper: plan

Written 2026-12-28 on the laptop. Nothing in the manuscript has been changed
yet. The decision on how to reply waits for the two measurements in
"To do on ipacgpu3" below.

Manuscript state: `paper/survey_enhancements.tex` at commit `55ccc6f`
(3 Dec 2026), identical to Overleaf's `main.tex`.

## The email

> Dear Emily, Shoubaneh,
>
> I read your paper with great interest, as there has been discussion about
> using NISP for WL in the past. This work is a useful exploration, but I do
> worry that the abstract paints a rather positive picture, because reaching
> the accuracy required for cosmic shear does not only rely on realistic image
> simulations (you may want to include Hoekstra et al. 2017 in the references
> in this regard, as it made this point for Euclid), but also an understanding
> of the instrumental systematics.
>
> VIS is designed to minimise instrumental effects (and still remains a
> challenge), while NISP observes using a filter that may lead to additional
> temporal PSF variation that may be difficult to model. This has not been
> explored in great detail, as far as I know, but this could be a major
> showstopper (it will depend on the application though). It would be
> interesting if someone were to explore this… Although you do mention that
> the PSF variation is ignored, I think the challenge in overcoming this
> hurdle could be highlighted more, especially because the NISP PSF is
> considerably larger than the VIS one.
>
> One thing that surprised me is that in §5.2 you mention that fixed-moment
> measurements failed for a fair fraction of the galaxies. In my experience,
> if an object is detected, you can compute its quadrupole moments. Do you
> understand why the measurements for these objects fail? It would be good to
> comment on this in the paper.
>
> Out of curiosity, Fig 8 compares the results as a function of SNR. Have you
> looked at size as well?
>
> Looking forward to hearing from you.
>
> Happy Holidays,
> Henk

## Point 1: abstract too positive, instrumental systematics, Hoekstra et al. 2017

He is right. What the paper says now:

- Abstract, last two sentences: "Residual networks are thus a practical route
  to improving observed-shape fidelity in Euclid near-infrared imaging.
  Establishing calibrated shear accuracy will require realistic simulations
  and independent validation accounting for noise, instrumental, cross-band,
  and selection effects."
- Discussion: the calibration sentence citing Cropper et al. 2013 mentions
  only "spatially varying PSFs".
- Nowhere: that the NISP PSF (about 0.46 arcsec FWHM) is much larger than
  VIS's, that it may vary in time, or that NISP was not designed for shapes.
- The shear-response simulations use only the four supplied stack effective
  PSFs.

Proposed edits (no new computation needed):

1. Abstract: soften "practical route", and make the closing sentence name
   knowledge of the PSF and instrument explicitly, not only simulations.
2. Discussion: a short paragraph on the instrumental hurdle. Larger PSF,
   possible temporal variation, no NISP PSF model at lensing accuracy, our
   simulations limited to four stack PSFs. Say that this could be a
   showstopper for cosmic shear and matters less for morphology or blending.
3. Cite Hoekstra et al. 2017 (MNRAS 468, 3295) beside the Cropper et al. 2013
   calibration sentence. It is not in any `.bib` file yet.

## Point 2: why fixed-moment measurements "fail"

Henk's intuition is correct: the moments are always computed. A "failure" is
a result we rejected. Success is defined in Sect. 4.2 as: aperture fully
covered, weighted flux positive, second-moment matrix positive definite.

Two causes:

- Masked aperture. `paper/model_shape_comparison.md` records 273 objects whose
  radius-25-pixel aperture is not fully covered once the common validity mask
  is applied.
- Non-positive-definite quadrupole. The weight is fixed at sigma = 10 target
  pixels (0.6 arcsec) on signed, unclipped images. For faint, small galaxies
  the noise and background in the wings push the matrix to unphysical values
  (|e| > 1).

Evidence for the second cause, JWST reference, from
`paper/diagnostics/shape_robustness_best49.json` (`all_objects`,
`nonpositive_determinant`):

| Change to JWST measurement | Non-positive-definite count |
|---|---|
| Nominal (sigma = 10 px) | 195 |
| Narrower weight (sigma = 8 px) | 114 |
| Wider weight (sigma = 12 px) | 253 |
| Background shifted up | 47 |
| Background shifted down | 326 |

Same file, nominal setup, other images: native NISP 221 non-positive-definite
and 147 incomplete apertures; ResNet 29 and 7.

Caveat: these counts are from an earlier run with a different mask (7
incomplete JWST apertures, not 273). They do not add up to the published
numbers, which are 1662 / 1741 / 1786 successes out of 2118 for JWST / native
NISP / ResNet, so 456 / 377 / 332 rejections.

Proposed edit: two or three sentences in Sect. 5.2 giving the split and the
cause, and replace "fail" with wording such as "rejected as unphysical".

## Point 3: size dependence (Fig. 8)

Not done for observed galaxies. The paper only notes that size varies between
S/N bins.

What the simulations (Fig. 9, Sect. 5.6) already show, normalised shear
response, native NISP against ResNet:

| Half-light radius | S/N | Native | ResNet |
|---|---|---|---|
| 0.18 arcsec | 100 | 0.42 | 0.80 |
| 0.35 arcsec | 100 | 0.64 | 0.89 |
| 0.65 arcsec | 100 | 0.82 | 0.92 |
| 0.65 arcsec | 50 | 0.81 | 0.85 |
| 0.65 arcsec | 20 | 0.77 | 0.72 |

So the gain is largest for compact galaxies and vanishes for large ones at
low S/N.

## To do on ipacgpu3

The per-galaxy arrays are git-ignored (`paper_figures/inputs/*.npz`) and are
not on the laptop.

Inputs:

- `paper_figures/inputs/cached_shapes_v02.npz` (frozen shapes behind Figs. 7
  and 8; described in `cached_shapes_v02.json`)
- `paper_figures/inputs/shape_snr_v02.npz` (S/N per object; described in
  `shape_snr_v02.json`)
- `runs/validation-shapes-full50-best/measurements.npz`
- data directory `/home/shemmati/Work/Projects/supernisp_nir_y_f115w_v1`
- code: `code/robust_shape_measurements.py`, `code/shape_diagnostics.py`
  (reason flags in `REASONS`), and the S/N analysis script
  `analyze_shape_snr.py`

Measurement A, failure split for the published run:

- For JWST, native NISP and ResNet, count rejections by reason
  (incomplete aperture, non-positive flux, non-positive Qxx / Qyy /
  determinant) on all 2118 validation objects, using the same masks as
  `cached_shapes_v02`. Flags overlap, so also give exclusive counts:
  aperture-only, quadrupole-only, both.
- Check the totals reproduce 456 / 377 / 332.
- Show how the rejected fraction depends on S/N and on size, to support the
  statement that these are faint, small galaxies.

Measurement B, shape gain against size:

- Same metric as Fig. 8: 100 * (1 - RMSE_model / RMSE_native), both
  ellipticity components, on the common sample (1446 fixed, 1498 adaptive),
  same bootstrap (2000 paired spatial-block draws, seed 20261017).
- Bin by size instead of S/N. Candidates: JWST adaptive-moment sigma (already
  measured) or COSMOS2020 `FLUX_RADIUS`. Fix the bin edges before looking at
  the gains.
- Size and S/N are correlated, so also make a size split within one or two
  S/N bins if the numbers allow.
- Report the fraction of fields entering each bin, as Fig. 8 does.

## After the measurements

1. Decide the reply to Henk: agree on points 1 and 2, give the failure split,
   report the size result.
2. Make the text edits: abstract, discussion paragraph, Sect. 5.2, new
   reference, and the size result as a second panel of Fig. 8 or a sentence.
3. Publish to Overleaf. Note that `scripts/overleaf.py publish` needs its
   sync-state file, which exists only on the machine that last published.
