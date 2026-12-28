"""Shape measurements without the full-aperture coverage requirement.

Rule (v03): invalid pixels are excluded from the moment sums and each image
uses its own validity mask. JWST and the learned reconstructions use the JWST
mask, native NISP its own mask, and the interpolations their strict input
support. A measurement is accepted when the weighted flux is positive and the
second-moment matrix is positive definite (fixed moments), or when the HSM fit
converges with positive size and amplitude and a centroid shift of at most ten
target pixels (adaptive moments). The sample selection already requires at
least 95% valid pixels and a fully valid central 5x5 NISP pixels.

The incomplete-aperture flag (column 1) is still recorded but no longer
enters `good`. Existing measurement modules are imported unchanged.
"""
import numpy as np
import torch

from shape_diagnostics import diagnose_moments, interpolation
from robust_shape_measurements import adaptive_moments, fixed_moments

APERTURE_FLAG = 1


def relax(measurement):
    """Recompute `good` ignoring the incomplete-aperture flag."""
    flags = np.asarray(measurement['flags']).copy()
    flags[:, APERTURE_FLAG] = False
    out = dict(measurement)
    out['good'] = ~flags.any(1)
    return out


def measure(image, mask, step=1., adaptive=False, **options):
    """image, mask: (N,H,W) arrays. Returns a relaxed measurement dict of arrays."""
    ti = torch.from_numpy(np.asarray(image, np.float64))[:, None]
    tm = torch.from_numpy(np.asarray(mask, bool))[:, None]
    if adaptive:
        return relax(adaptive_moments(ti, tm, pixel_step=step, **options))
    if options:
        return relax({k: v.numpy() for k, v in fixed_moments(ti, tm, pixel_step=step, **options).items()})
    return relax({k: v.numpy() for k, v in diagnose_moments(ti, tm, pixel_step=step).items()})


def support_masks(nisp_valid):
    """Strict interpolation support on the 205x205 target grid from (N,41,41) masks."""
    t = torch.from_numpy(np.asarray(nisp_valid, bool))[:, None]
    zeros = torch.zeros(t.shape)
    return {mode: interpolation(zeros, t, mode)[1][:, 0].numpy() for mode in ['bilinear', 'bicubic']}


def theil_sen(x, y):
    """Median pairwise slope; subsample-free exact version for a few thousand points."""
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    keep = dx != 0
    return float(np.median((y[j] - y[i])[keep] / dx[keep]))
