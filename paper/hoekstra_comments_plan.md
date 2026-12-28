# Henk Hoekstra's comments on the paper: plan

Written 2026-12-28 on the laptop; measurements and manuscript edits were made
the same day on ipacgpu3. Commit `6695277` (published to Overleaf) holds the
first round of edits. After that the full-aperture coverage cut was removed
and every shape number re-measured (see "Coverage cut removed"); those
changes are in the working tree, not yet committed or published. The reply to
Henk has not been sent.

Sections "Point 2", "Results" A and B below describe the earlier (v02)
measurements with the coverage cut and are kept as a record.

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

These robustness counts are from an earlier run with a different mask (7
incomplete JWST apertures, not 273). The split for the published run is in
"Results" below.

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

## Results (ipacgpu3, 2026-12-28)

Script `code/analyze_shape_size.py`, output
`paper/diagnostics/hoekstra_followup_v01.json`. Frozen `cached_shapes_v02`
shapes, no inference. Neither file is committed yet.

### A. Why fixed-moment measurements are rejected

The totals reproduce the published 456 / 377 / 332.

| Of 2118 | JWST | Native NISP | ResNet |
|---|---|---|---|
| Rejected | 456 | 377 | 332 |
| Masked aperture only | 245 | 127 | 266 |
| Unphysical moments only | 183 | 230 | 59 |
| Both | 28 | 20 | 7 |
| Unphysical, of those with a complete aperture | 183 / 1845 (10%) | 230 / 1971 (12%) | 59 / 1845 (3%) |

"Unphysical" means non-positive weighted flux or a quadrupole matrix that is
not positive definite. Non-positive flux alone is 0 / 1 / 16 objects.

- More than half of the JWST rejections (273 of 456) are masked apertures and
  say nothing about the measurement. JWST and the reconstructions share the
  common validity mask (273 incomplete); native NISP uses its own (147).
- The unphysical rejections are all faint. Share of complete-aperture objects
  rejected as unphysical, by NISP S/N:

| S/N | JWST | Native NISP | ResNet |
|---|---|---|---|
| < 5 | 168 / 538 (31%) | 219 / 576 (38%) | 59 / 538 (11%) |
| 5 to 10 | 15 / 481 (3%) | 11 / 516 (2%) | 0 / 481 |
| ≥ 10 | 0 / 826 | 0 / 879 | 0 / 826 |

- By magnitude: none brighter than F814W = 23; 2% at 23 to 24; 25% / 29% / 8%
  at 24 to 25.
- By size (JWST adaptive sigma, only where that fit converged): 11 to 18% in
  the three smaller quartiles (sigma < 0.31 arcsec), 1 to 2% in the largest.

So Henk is right that the moments can always be computed. What we call a
failure is a masked stamp or, at S/N < 10, a noise-dominated quadrupole with
a fixed 0.6 arcsec weight.

### B. Shape gain against size

Size is the JWST adaptive-moment sigma (observed, includes the JWST PSF),
split at the quartiles of all 1767 objects where it is measured: 0.14, 0.22,
0.31 arcsec. Edges were fixed before computing gains. Same metric and
bootstrap as Fig. 8. ResNet gain over native NISP, with 95% intervals:

| JWST sigma (arcsec) | Fixed moments | n | Adaptive moments | n |
|---|---|---|---|---|
| < 0.14 | 17% [11, 23] | 328 | 12% [8, 15] | 365 |
| 0.14 to 0.22 | 21% [13, 28] | 295 | 13% [10, 16] | 355 |
| 0.22 to 0.31 | 19% [13, 23] | 351 | 8% [2, 14] | 378 |
| > 0.31 | 19% [12, 25] | 421 | 5% [-4, 12] | 400 |

The fixed-moment sample here is 1395 of the 1446 common objects (51 have no
JWST adaptive size); its overall gain is 19.0%.

- Fixed moments: no size trend.
- Adaptive moments: the gain declines from about 12% to about 5% with size,
  and is consistent with zero in the largest quartile. Intervals overlap.
- S/N remains the dominant variable. Size split at the median (0.22 arcsec)
  inside S/N bins, ResNet gain, small / large:

| S/N | Fixed | Adaptive |
|---|---|---|
| 5 to 10 | 18% / 18% | 10% / 8% |
| 10 to 20 | 14% / 21% | 14% / 13% |
| 20 to 50 | 26% / 40% | 27% / 35% |
| ≥ 50 | 61% / 68% | 30% / 60% |

  At fixed S/N above 10 the larger half gains more, the opposite of the
  pooled adaptive trend. The pooled decline with size is therefore partly a
  mix of S/N within each size bin, not a pure size effect. The ≥ 50 bin has
  only 67 and 48 objects.
- COSMOS2020 `FLUX_RADIUS` is not a useful size here: the sample spans only
  4.0 to 5.5 pixels (seeing-limited) and its rank correlation with the JWST
  size is 0.31. Quartiles in it show no trend (fixed 21 / 20 / 16 / 19%).
- This does not contradict Fig. 9: the simulations measure shear response,
  where compact galaxies gain most; the observed metric is ellipticity RMSE,
  which is noise-dominated for the small, faint galaxies.

## What Hoekstra et al. 2017 offers beyond the citation

Read in full from arXiv:1609.03281v2 on 2026-12-28. The journal reference
(MNRAS 468, 3295) is not printed in the preprint; check it on ADS when adding
the bib entry.

What the paper is: KSB moments on simulated VIS-like images (0.1 arcsec
pixels, Airy PSF), measuring how the multiplicative bias changes with the
simulation inputs. It explicitly does not treat PSF modelling, varying PSFs or
selection bias. So it supports the "simulations must be realistic" point, not
the instrumental one. For the PSF point it cites Paulin-Henriksson et al.
2008 and Massey et al. 2013; neither is in our `.bib` files.

Worth adding, in order of value:

1. Discussion, shear-response paragraph. Their Sect. 2: what matters is not
   the size of a bias but how sensitive it is to things we know poorly; "a
   robust bias may be preferred over a smaller bias that is more sensitive".
   This reframes our Fig. 9 result. A ResNet response below one is not itself
   the obstacle; the obstacle is that it runs from 0.72 to 0.92 with size and
   S/N, so calibrating it needs those distributions, and for a learned model
   the training population, known very precisely. For scale, their KSB bias
   changes by 0.0066 for a 10% change in galaxy size. One sentence.
2. Discussion, new instrumental paragraph (point 1 of the email). Their
   Sect. 2 restates that sensitivity to PSF errors scales with the square of
   PSF size over galaxy size. That turns "the NISP PSF is much larger" into a
   quantitative statement: at 0.46 arcsec FWHM the PSF must be known several
   times better than for VIS for the same galaxy. Cite Paulin-Henriksson et
   al. 2008 and Massey et al. 2013 for this, not H17.
3. Introduction, the sentence on sensitivity to the galaxy population. Cite
   H17 beside the Jansen paper: it showed the bias depends on the input sizes,
   ellipticities, local galaxy density and galaxies below the detection limit.
   This is the placement Henk asked for. A citation and a clause.
4. Sect. 5.2 or the robustness sentence. Their Sect. 8 finds the background
   estimate is "an essential aspect" of a moment measurement (bias -0.046
   with a local background, -0.038 with the true one). Our own largest
   robustness effect is the background offset. A citation there is cheap and
   also supports the answer to his point 2.

Considered and left out: blending and undetected faint galaxies in detail
(our discussion already lists blends; a NISP-specific statement would need a
test we have not done), star density, magnification, count slopes, the
ellipticity distribution, and the 1e-4 simulation budget.

One difference to keep in mind for the reply: their weight is matched to each
galaxy (sigma = half-light radius / sqrt 2) with a local background fit. Ours
is fixed at 0.6 arcsec for all galaxies, about three times the median JWST
size of 0.22 arcsec, with one constant background per stamp. That is why our
quadrupoles go non-positive-definite at low S/N more often than Henk expects.

## Coverage cut removed (v03, 2026-12-28)

Why: the old rule rejected any galaxy with an invalid pixel anywhere in the
radius-25 aperture. Of the 273 JWST rejections, only 7 had a missing JWST
pixel; 266 came from a flagged NISP pixel, spread over a 4x4 block of NISP
pixels by the strict bicubic-support mask that JWST and the reconstructions
shared. The flagged pixels are few (usually one to three of 81) and none is
within two NISP pixels of the centre.

New rule: invalid pixels are excluded from the sums and there is no coverage
requirement. Each image uses its own mask: JWST and the learned
reconstructions the JWST mask, native NISP its own, the interpolations their
strict input support. Adaptive moments mask invalid pixels in the fit.

Code: `code/relaxed_shapes.py`, `code/analyze_relaxed_shapes.py`,
`code/relaxed_robustness.py`. Outputs: `paper_figures/inputs/cached_shapes_v03`
and `shape_snr_v03` (npz, git-ignored, and json),
`paper/diagnostics/relaxed_shapes_v03.json`, `relaxed_robustness_v03.json`,
`relaxed_split_v03.json`. Figures: `shape_hexbin_v09.pdf`,
`shape_dependence_v06.pdf`.

| Quantity | With cut (v02) | Without cut (v03) |
|---|---|---|
| Fixed successes, JWST / native / ResNet | 1662 / 1741 / 1786 | 1907 / 1868 / 2052 |
| Adaptive successes | 1767 / 1685 / 1742 | 2027 / 1803 / 1994 |
| Common sample, fixed / adaptive | 1446 / 1498 | 1656 / 1708 |
| ResNet gain, fixed | 19.3% (16.6-21.9) | 19.5% (17.1-21.9) |
| ResNet gain, adaptive | 10.6% (7.3-13.2) | 11.0% (8.1-13.5) |
| Gain at S/N >= 50, fixed / adaptive | 63.0% / 39.8% | 64.6% / 34.4% |
| Lowest S/N bin entering, fixed / adaptive | 29% / 47% | 33% / 55% |
| Test sample gain, fixed / adaptive | 18.7% / 12.3% | 18.6% / 11.7% |
| Size quartiles, fixed | 17-21% | 18-20% |
| Size quartiles, adaptive | 12% to 5% | 13% to 7% |

Fixed-moment rejections are now only unphysical moments: 211 (JWST), 250
(native NISP), 66 (ResNet) of 2118, all at S/N below 10.

Two caveats:

- The robustness input-noise variations use new noise draws (CPU generator),
  so they are not bit-identical to the October run.
- The model-variant comparison in Sect. 5.4 (now 1.1%) was recomputed from
  cached ellipticities that still use the old shared mask, with only the
  coverage flag dropped; the variant images are not cached.

## Matched-weight test (2026-12-28)

ACS F814W shape columns for COSMOS2020 Classic were read from IRSA TAP (table
`cosmos2020c`) into `catalog/cosmos2020c_acs_shapes_f814w_lt25p1.csv`
(git-ignored). Script `code/analyze_matched_weight.py`, output
`paper/diagnostics/matched_weight_f814w_v01.json`. Weight width: quadrature
sum of sqrt(A*B) in F814W and the NISP PSF Gaussian width; median 0.27 arcsec.

| | Fixed 0.6 arcsec | Matched |
|---|---|---|
| Measurable in JWST, native, ResNet (of 2118) | 1749 | 2081 |
| ResNet gain, all | 19.4% (17.0-21.8) | 14.9% (11.9-17.5) |
| On the 1741 accepted by both | 19.5% | 16.8% |
| Slope, native to ResNet | 0.67 to 0.78 | 0.49 to 0.70 |
| Gain by S/N bin (<5, 5-10, 10-20, 20-50, >=50) | 21 / 17 / 17 / 32 / 65% | 11 / 14 / 32 / 49 / 72% |

The F814W size tracks the JWST adaptive size only moderately (rank
correlation 0.48, median ratio 0.84). In the manuscript this is described in
the robustness method and reported after the robustness results in Sect. 5.2.

## Draft reply to Henk

> Dear Henk,
>
> Thank you for the careful reading, and over the holidays.
>
> We agree on the main point and have revised the paper. The abstract is
> toned down, and the discussion now has a paragraph on the instrument: NISP
> was not designed for shapes, its PSF is about three times broader than that
> of VIS and may vary in time, and no PSF model exists at lensing accuracy. We
> say this could prove prohibitive for cosmic shear while mattering less for
> morphology and deblending. Hoekstra et al. (2017) is now cited.
>
> You are right that the moments can always be computed, and your question
> made us look at what we were rejecting. More than half were galaxies with a
> flagged NISP pixel somewhere in the aperture, usually one to three pixels
> near its edge, which was needlessly strict. We now exclude flagged pixels
> from the sums and have redone all shape measurements. The samples are about
> 15% larger and the results are unchanged (19.5% and 11.0% lower ellipticity
> RMSE with fixed and adaptive moments). The remaining rejections (211 of
> 2118 in JWST, 250 in native NISP, 66 in the reconstruction) have a
> non-positive flux or a second-moment matrix that is not positive definite.
> All have S/N below 10: our weight is fixed at 0.6 arcsec, about three times
> the typical galaxy size, so noise dominates. We kept it fixed so that every
> image is measured identically and no JWST size enters the NISP measurement,
> and the paper now says so. As a check we also matched the weight to each
> galaxy's HST F814W size: 98% of the galaxies are then measurable in all
> three images, and the reconstruction still reduces the ellipticity RMSE, by
> 15% overall and by 31 to 72% above S/N of 10.
>
> On size: we had not looked, so we did. With fixed moments the gain shows no
> trend with size (18 to 20% in every quartile). With adaptive moments it
> falls from about 13% for the smallest galaxies to about 7% for the largest.
> S/N remains the stronger variable.
>
> The revised version is on Overleaf.
>
> Best wishes and happy holidays,
> Shoubaneh and Emily
