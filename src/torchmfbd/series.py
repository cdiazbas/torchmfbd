"""Restore a time series with anchors: each step fitted from its own frames, the bad ones held by an image of the object.

A burst taken in bad seeing does not fix the amplitude of its PSFs (a soft object through mild PSFs explains the frames as
well as a sharp object through strong ones), and the PSFs are what the other wavelengths of the instrument are restored
with. Here each step gets an anchor, an estimate of the object at the time of its burst built from the good steps around
it, which enters the fit as one more frame seen through the diffraction PSF (Deconvolution.add_anchor). The steps:

1. fill_dead_pixels: pixels that are zero in every frame of a burst, filled from their neighbourhood.
2. select_frames: the K frames of highest contrast of each burst.
3. A first restoration of every step without anchor and without time (the "usual" fit), the source of the anchors.
4. good_steps: the steps whose usual restoration is above the median contrast of the series.
5. blend_anchors: for each step, the nearest good steps before and after it, moved to the time of the step along the
   optical flow between them and blended with weights (1 - f, f) by the distance in time. The flow is measured between
   the two good steps, never against the step itself.
6. anchor_gate, anchor_weights: the anchor counts as M = 30 frames where it is at least as sharp as the step's own
   usual restoration (amplitude ratio g >= 0.88 at 0.1-0.3 of the cutoff), and not at all where it is not.
7. restore_series: windows of consecutive steps (plan_time_windows) fitted with the time term and the anchors.
8. departure, flag_steps, hybrid: keep the usual restoration where a step is as close to its neighbours as the good steps
   are, and the anchored one where it is not; in the narrow band mixed per band with the blend of its neighbours
   (band_mix), on the flags of the wide band. narrowband_object restores the narrow band of a burst with the PSFs of its
   anchored wide band, NoiseWhitening whitens a camera whose noise is not white.

Measured on the CHROMIS 2026-05-09 wide-band series (2026-12-05/06; 25 tiles of 512 px, 50 steps at 4.58 s, 55 of 165
frames per step, T4): on a tile with a sunspot the worst steps went from contrast 0.137 (usual fit) to 0.203 (step 44),
against 0.195 with the time term and no anchor; over the field, the bad steps 0.194 -> 0.219, the good steps 0.225 ->
0.231 (dead-pixel areas left out). Against the time term alone the good steps lose a little (step 40 of that tile 0.237
-> 0.231). An anchor warped onto the step's own soft restoration (an optical flow of 10 px on the worst steps) tore the
granulation and made the bad steps worse than no anchor at all: the flow must come from the good steps only.
"""
import copy
import json

import numpy as np
import torch
from scipy.ndimage import binary_dilation, find_objects, gaussian_filter, label

__all__ = ['change_spectrum', 'fill_dead_pixels', 'select_frames', 'good_steps', 'blend_anchors', 'anchor_gate', 'anchor_weights', 'drop_far_anchors',
           'cutoff_frequency', 'restore_series', 'departure', 'flag_steps', 'band_mix', 'hybrid', 'BAND_MIX',
           'NoiseWhitening', 'narrowband_object', 'blend_transfers', 'prior_variance', 'prior_variance_at', 'restore_gp', 'snr_flags',
           'psf_error_by_snr']


def fill_dead_pixels(frames, dilate=2, sigma=6.0, margin=24, zero=1e-6):
    """
    Fill the pixels that are zero in every frame of a burst (dead pixels of the camera).

    Gain-0 pixels left by the calibration are zero in every frame; a cluster larger than a median filter's box stays
    zero, and its edges ring through the restoration (a star-shaped artefact of ~200 px around a 66-px cluster in the
    CHROMIS 2026-05-09 series, which inflated the contrast of the tiles around it). The cluster, dilated by `dilate` px,
    is replaced in each frame by a normalised convolution of that frame (a Gaussian of `sigma` px over the valid
    pixels), computed in a box of `margin` px around the cluster.

    Parameters
    ----------
    frames : np.ndarray
        (n_frames, ny, nx), raw (before any normalisation).

    Returns
    -------
    filled : np.ndarray
        float32 copy with the clusters filled (the input itself, unchanged, if there are none).
    mask : np.ndarray
        The dilated mask of the filled pixels.
    n_clusters : int
    """
    x = np.asarray(frames)
    z = (x <= zero).all(axis=0)
    if not z.any():
        return x, z, 0
    zm = binary_dilation(z, iterations=dilate)
    lab, n = label(zm, structure=np.ones((3, 3)))
    y = np.array(x, dtype=np.float32, copy=True)
    for sl in find_objects(lab):
        a0 = max(sl[0].start - margin, 0); a1 = min(sl[0].stop + margin, x.shape[1])
        b0 = max(sl[1].start - margin, 0); b1 = min(sl[1].stop + margin, x.shape[2])
        m = zm[a0:a1, b0:b1]
        w = gaussian_filter((~m).astype(np.float64), sigma)
        for k in range(x.shape[0]):
            fr = y[k, a0:a1, b0:b1].astype(np.float64)
            f = gaussian_filter(np.where(m, 0.0, fr), sigma) / np.maximum(w, 1e-6)
            y[k, a0:a1, b0:b1] = np.where(m, f, fr).astype(np.float32)
    return y, zm, n


def select_frames(frames, k):
    """
    The k frames of highest contrast (std / mean over the image) of a burst, best first.

    Returns
    -------
    frames[sel], sel
    """
    x = np.asarray(frames)
    c = x.std(axis=(-1, -2)) / x.mean(axis=(-1, -2))
    sel = np.argsort(-c)[:k]
    return x[sel], sel


def good_steps(images):
    """
    The steps whose restoration is sharper than the median step of the series.

    Parameters
    ----------
    images : np.ndarray
        (n_t, ny, nx), one restoration per step without anchor (the usual fit).

    Returns
    -------
    good : list of int
        Steps with contrast above the median of the series.
    contrast : np.ndarray
        (n_t,) std / mean of each image.
    """
    U = np.asarray(images, dtype=np.float64)
    con = np.array([U[t].std() / U[t].mean() for t in range(U.shape[0])])
    return [t for t in range(U.shape[0]) if con[t] > np.median(con)], con


def blend_anchors(images, good, radius=12, smooth=2.0, crop=None):
    """
    One anchor per step: the nearest good steps before and after it, moved to its time along the flow between them.

    For a step t between the good steps b < t < a, with f = (t - b) / (a - b): the optical flow from b to a and from a
    to b (skimage optical_flow_ilk, window radius `radius`, on images smoothed by `smooth` px and divided by their
    mean), b moved by f of its flow, a by 1 - f of its own, and the blend (1 - f) b' + f a'. A step with a good step on
    one side only takes that step unmoved. A step is never its own source, and the flow is never measured against the
    step: on the worst steps of the CHROMIS 2026-05-09 series a flow measured against the step's own soft restoration
    reached 10 px rms and tore the anchor (2026-12-06).

    Parameters
    ----------
    images : np.ndarray
        (n_t, ny, nx), the usual restorations. A margin around the region of interest gives the flow room at the edges.
    good : list of int
        Steps the anchors are built from (good_steps).
    radius, smooth : float
        Window radius of the flow and the smoothing of the images it is measured on, in pixels.
    crop : tuple of slice, optional
        Region of the result, applied after the warp (the margin is cut away).

    Returns
    -------
    anchors : np.ndarray
        (n_t, ny', nx') float32, each divided by its mean.
    info : dict
        src_b, src_a (the good steps used, -1 for none), one_sided, f (the time weight of a).
    """
    from skimage.registration import optical_flow_ilk
    from skimage.transform import warp

    C = np.asarray(images, dtype=np.float64)
    n_t = C.shape[0]
    crop = crop if crop is not None else (slice(None), slice(None))
    good = sorted(int(g) for g in good)
    if not good:
        raise ValueError("blend_anchors needs at least one good step")
    sm = lambda x: gaussian_filter(x / x.mean(), smooth)
    rr, cc = np.meshgrid(np.arange(C.shape[1]), np.arange(C.shape[2]), indexing="ij")
    out, info = [], dict(src_b=[], src_a=[], one_sided=[], f=[])
    for t in range(n_t):
        bs = [g for g in good if g < t]
        as_ = [g for g in good if g > t]
        b = bs[-1] if bs else None
        a = as_[0] if as_ else None
        if b is None or a is None:
            s = a if b is None else b
            img = C[s][crop]
            f, one = (0.0 if b is not None else 1.0), True
        else:
            B, A = C[b], C[a]
            f = (t - b) / (a - b)
            v, u = optical_flow_ilk(sm(A), sm(B), radius=radius)
            Bw = warp(B, np.array([rr + f * v, cc + f * u]), mode="edge")
            v2, u2 = optical_flow_ilk(sm(B), sm(A), radius=radius)
            Aw = warp(A, np.array([rr + (1 - f) * v2, cc + (1 - f) * u2]), mode="edge")
            img = ((1 - f) * Bw + f * Aw)[crop]
            one = False
        out.append(img / img.mean())
        info["src_b"].append(-1 if b is None else b)
        info["src_a"].append(-1 if a is None else a)
        info["one_sided"].append(one)
        info["f"].append(f)
    return np.stack(out).astype(np.float32), info



def blend_transfers(gains, info):
    """
    The transfer of each anchor of blend_anchors: the gains of its good steps blended with the same weights.

    An anchor made of usual restorations is the object seen through their filters, not through the diffraction OTF
    (Deconvolution.add_anchor, transfer). The flow moves the images but barely their spectra, so the anchor of a step
    between b and a, (1 - f) b' + f a', has the transfer (1 - f) F_b + f F_a, and a step with one good step on one
    side that step's.

    Parameters
    ----------
    gains : np.ndarray
        (n_t, ...) the object_gain of each step's usual fit (e.g. (n_t, n_patches, n, n), in the patches of the fit).
    info : dict
        The info of blend_anchors (src_b, src_a, f).

    Returns
    -------
    np.ndarray
        (n_t, ...) float32.
    """
    G = np.asarray(gains, dtype=np.float32)
    out = []
    for b, a, f in zip(info["src_b"], info["src_a"], info["f"]):
        b, a, f = int(b), int(a), float(f)
        if b < 0 and a < 0:
            raise ValueError("blend_transfers: a step without good steps on either side")
        out.append(G[a] if b < 0 else G[b] if a < 0 else (1.0 - f) * G[b] + f * G[a])
    return np.stack(out).astype(np.float32)

def cutoff_frequency(config):
    """Diffraction cutoff of the configuration in cycles per pixel: D / lambda in arcsec^-1 times the pixel size."""
    lam_cm = float(config['object1']['wavelength']) * 1e-8
    return config['telescope']['diameter'] / lam_cm / 206265.0 * config['images']['pix_size']


def _radial_power(img, rho, ib, hw, border):
    a = np.asarray(img, np.float64)
    a = a[border:a.shape[0] - border, border:a.shape[1] - border]
    a = a / a.mean()
    p = np.abs(np.fft.fft2((a - 1) * hw)) ** 2
    return np.bincount(ib.ravel(), p.ravel(), minlength=61) / np.maximum(np.bincount(ib.ravel(), minlength=61), 1)


def anchor_gate(anchors, images, cutoff, band=(0.1, 0.3), border=50):
    """
    How sharp each anchor is against the step's own usual restoration: g = mean over `band` (in units of the cutoff)
    of the ratio of their radial amplitude spectra, on the image without a border of `border` px, Hann-windowed.

    g ~ 1 for a good step whose anchor is a blend of equally good neighbours; g of 1.5-10 on bad steps, whose own
    restoration is soft (CHROMIS 2026-05-09, tile 1_1, 2026-12-04).

    Parameters
    ----------
    anchors, images : np.ndarray
        (n_t, ny, nx), the anchors and the usual restorations on the same grid.
    cutoff : float
        Diffraction cutoff in cycles per pixel (cutoff_frequency).

    Returns
    -------
    np.ndarray
        (n_t,) g of each step.
    """
    n_y, n_x = anchors.shape[-2] - 2 * border, anchors.shape[-1] - 2 * border
    if n_y != n_x:
        raise ValueError(f"anchor_gate works on square images, got {n_y} x {n_x} without the border")
    fq = np.fft.fftfreq(n_y)
    rho = np.hypot(*np.meshgrid(fq, fq, indexing="ij")) / cutoff
    hw = np.outer(np.hanning(n_y), np.hanning(n_y))
    ib = np.clip((rho * 40).astype(int), 0, 60)
    bins = np.arange(int(round(band[0] * 40)), int(round(band[1] * 40)))
    g = []
    for t in range(anchors.shape[0]):
        ra = _radial_power(anchors[t], rho, ib, hw, border)
        ru = _radial_power(images[t], rho, ib, hw, border)
        g.append(float(np.mean(np.sqrt(ra[bins] / ru[bins]))))
    return np.array(g)


def anchor_weights(g, threshold=0.88, weight=30.0):
    """
    Weight of each step's anchor in equivalent frames: `weight` where g >= threshold, else 0 (no anchor).

    M = 30 for bursts of 12 to 165 frames: the weight that made the PSFs of harsh synthetic steps best for restoring
    another object did not depend on the number of frames (synthetic bursts, 2026-12-02/03). The gate drops anchors softer
    than the step's own restoration, which would pull its PSFs towards the anchor's blur.
    """
    g = np.asarray(g, dtype=np.float64)
    return np.where(g >= threshold, weight, 0.0)


def drop_far_anchors(weights, good, info, max_distance=2):
    """
    No anchor for a good step whose anchor comes only from steps more than max_distance away.

    A good step is anchored on the blend of its nearest good neighbours (blend_anchors), so at the end of a run of good
    steps, or of the series, its anchor can come from a step far back. The Sun has changed by then: on the 8542 series
    of examples/spot_8542_anchor, step 46, good between bad steps and anchored on step 41 alone, came out over-sharpened
    as soon as its neighbours stopped holding it (spectral time weight: contrast 0.124 against 0.110 of its usual fit);
    alone with that anchor it was over-sharpened with any loss (0.126-0.127; 0.111 without the anchor). Without the
    anchors of steps 23 and 46 (the two such steps) step 46 came to 0.114 and nothing else changed (2026-12-08). Not
    measured against a truth: the synthetic series had no such step.

    Parameters
    ----------
    weights : array-like
        (n_t,) anchor weights (anchor_weights).
    good : sequence of int
        The good steps.
    info : dict
        The second output of blend_anchors (src_b, src_a: the steps the anchor of each step comes from, -1 for none).
    max_distance : int
        Largest distance, in steps, of the nearest source of a good step's anchor.

    Returns
    -------
    numpy.ndarray
        The weights with those anchors set to 0.
    """
    w = np.array(weights, dtype=np.float64, copy=True)
    for t in good:
        t = int(t)
        d = [abs(t - int(s[t])) for s in (info["src_b"], info["src_a"]) if int(s[t]) >= 0]
        if d and min(d) > max_distance:
            w[t] = 0.0
    return w


BAND_MIX = ((0.0, 0.06, 0.0), (0.06, 0.1, 0.6), (0.1, 0.15, 0.4), (0.15, 0.2, 0.4), (0.2, 0.3, 0.8))
"""Weight of the step's own object per band (from, to, weight; bands in units of the cutoff, 1 above the last). Chosen
on the K core of CHROMIS 2026-05-09 (tile 1_1, steps 43-46, 2026-12-07) as the weights that best predicted held-out
frames, on the tunings they were chosen on; on other tunings the table predicted no better than the frames alone. What it
buys is coherence in time (hybrid): the largest scales come from the blend alone."""


def _rho(shape, cutoff):
    fy, fx = np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1])
    return np.hypot(*np.meshgrid(fy, fx, indexing="ij")) / cutoff


def _band_power(x, rho, window, band):
    x = np.asarray(x, np.float64)
    p = np.abs(np.fft.fft2((x / x.mean() - 1.0) * window)) ** 2
    return float(p[(rho >= band[0]) & (rho < band[1])].mean())


def departure(images, good, cutoff, band=(0.02, 0.06), radius=12, smooth=2.0):
    """
    How far each step departs from the blend of its good neighbours at the largest scales.

    d = P(image - blend) / P(blend), P the mean power of the image divided by its mean, Hann-windowed, over `band` (in
    units of the cutoff), and the blend that of blend_anchors from the nearest good steps before and after the step
    (never the step itself, also for a good one). A step with a good step on one side only is not judged (nan): its
    blend is a step moved by nothing, and the motion alone would flag it.

    At the bad steps of CHROMIS 2026-05-09 every channel keeps a fraction of the large-scale power of the blend (WB
    and K core 0.27 and 0.21 against 1.01 and 0.99 at good steps, tile 1_1, 2026-12-07), the seeing of the burst more
    than the fit: this is the yardstick the anchored products are switched on by (flag_steps).

    Parameters
    ----------
    images : np.ndarray
        (n_t, ny, nx), the restorations of the series (the usual fit for the wide band).
    good : list of int
        Steps the blends are built from (good_steps, or a seeing proxy).
    cutoff : float
        Diffraction cutoff in cycles per pixel (cutoff_frequency).
    band : (float, float)
        Band in units of the cutoff.
    radius, smooth : float
        As blend_anchors.

    Returns
    -------
    np.ndarray
        (n_t,) d of each step, nan where the step has a good step on one side only.
    """
    U = np.asarray(images, dtype=np.float64)
    good = sorted(int(g) for g in good)
    rho = _rho(U.shape[1:], cutoff)
    window = np.outer(np.hanning(U.shape[1]), np.hanning(U.shape[2]))
    blends, info = blend_anchors(U, good, radius=radius, smooth=smooth)
    d = np.full(U.shape[0], np.nan)
    for t in range(U.shape[0]):
        if info["one_sided"][t]:
            continue
        b = np.asarray(blends[t], np.float64)
        d[t] = _band_power(U[t] / U[t].mean() - b + 1.0, rho, window, band) / _band_power(b, rho, window, band)
    return d


def flag_steps(d, good, threshold=None, q=95.0, keep=()):
    """
    The steps that depart from their neighbours more than the good steps do from theirs.

    The threshold is the q-th percentile of d over the good steps unless given, so about 100 - q % of the good steps
    of the series it is taken from are flagged by construction (one of four in the tests). On the wide band of tile 1_1
    the 95th percentile of its 37 good steps (0.0454) flagged 10 of its 11 bad steps, and on three other tiles (plage,
    umbra, quiet Sun; steps 40-49) 4 of 4 bad and 0 of 5 good, with the threshold of tile 1_1 (2026-12-07/08).

    Flag the narrow band by the wide band's step (the flags of the wide band for every tuning): flagged tuning by tuning
    with its own d, the first tunings of a step whose seeing improved during the scan and the last ones of a step whose
    seeing degraded were missed (32-34 of 44 bad tunings), and kept a visible dip in contrast; by the wide-band step all
    44 were flagged, none of 55 good, and the flicker of the bad steps fell within that of the good ones (2026-12-08).

    Pass the steps a seeing proxy calls good as `keep`: the threshold flags about 100 - q % of the good steps by
    construction, and a flagged good step trades its own restoration for the anchored one. On tile 1_1, steps 38-49, the
    sharpest step (40, d 0.0483 against 0.0454) was flagged and softened (wide band 0.242 -> 0.230, K core 0.343 ->
    0.329); kept, the flags were 4 of 4 bad steps and none of 6 good, and nothing else changed on two tiles and two
    windows of bad steps (2026-12-08).

    Parameters
    ----------
    d : array-like
        (n_t,) departure of each step (nan: not judged, never flagged).
    good : list of int
        The good steps the threshold is taken from.
    threshold : float, optional
        Fixed threshold, e.g. one calibrated on another tile of the same data set.
    q : float
        Percentile of d over the good steps.
    keep : iterable of int
        Steps never flagged, whatever their d (e.g. the good steps by a seeing proxy).

    Returns
    -------
    flags : np.ndarray
        (n_t,) bool.
    threshold : float
        The threshold used.
    """
    d = np.asarray(d, dtype=np.float64)
    if threshold is None:
        dg = d[[int(g) for g in good]]
        dg = dg[np.isfinite(dg)]
        if dg.size == 0:
            raise ValueError("flag_steps: no good step with a finite departure to take the threshold from")
        threshold = float(np.percentile(dg, q))
    flags = np.where(np.isfinite(d), d, -np.inf) > threshold
    flags[[int(k) for k in keep]] = False
    return flags, float(threshold)


def band_mix(image, reference, cutoff, table=BAND_MIX):
    """
    The image at the scales where it is trusted, the reference elsewhere: per band of the table, weight w of the
    image's Fourier transform and 1 - w of the reference's (w = 1 above the last band).

    Parameters
    ----------
    image, reference : np.ndarray
        (ny, nx), each divided by its mean.
    cutoff : float
        Diffraction cutoff in cycles per pixel.
    table : sequence of (float, float, float)
        (from, to, weight of the image), bands in units of the cutoff (BAND_MIX).

    Returns
    -------
    np.ndarray
        (ny, nx).
    """
    image, reference = np.asarray(image, np.float64), np.asarray(reference, np.float64)
    if image.shape != reference.shape:
        raise ValueError(f"band_mix: image {image.shape} and reference {reference.shape} differ")
    rho = _rho(image.shape, cutoff)
    w = np.ones(image.shape)
    for a, b, wt in table:
        w[(rho >= a) & (rho < b)] = wt
    return np.real(np.fft.ifft2(w * np.fft.fft2(image) + (1.0 - w) * np.fft.fft2(reference)))


def hybrid(usual, anchored, flags, good, cutoff=None, table=BAND_MIX, radius=12, smooth=2.0):
    """
    The series as kept: the usual restoration at the unflagged steps, the anchored one at the flagged steps.

    With a cutoff (the narrow band), a flagged step is band_mix of its anchored object with the blend of the anchored
    objects of its good neighbours (blend_anchors); without one (the wide band), the anchored object as it is; either
    scaled to the mean of the usual restoration of that step, so the series keeps its level. An unflagged step is the
    usual restoration, unchanged.

    The narrow band at the bad steps of CHROMIS 2026-05-09 (K core): the anchored object alone changed more from one step
    to the next than the good steps do (flicker 0.64 and 1.12 at 0.02-0.06 and 0.06-0.1 of the cutoff, good steps up to
    0.31 and 0.75), the mix with the blend did not (0.008, 0.254); contrast of steps 43-46 0.300-0.315, against 0.237-0.277
    usual and 0.343 at step 40 (tile 1_1, 2026-12-07). Over four tiles (sunspot, plage, umbra, quiet Sun) the good steps
    were unchanged and the bad ones moved towards their neighbours (2026-12-08).

    Parameters
    ----------
    usual, anchored : np.ndarray
        (n_t, ny, nx) the usual and the anchored restorations of one channel (one tuning). The anchored ones are
        needed at the flagged steps and, with a cutoff, at the good steps around them.
    flags : array-like
        (n_t,) bool (flag_steps; for the narrow band, those of the wide band).
    good : list of int
        Good steps for the blend.
    cutoff : float, optional
        Diffraction cutoff in cycles per pixel; None: no mix (wide band).
    table, radius, smooth :
        As band_mix and blend_anchors.

    Returns
    -------
    np.ndarray
        (n_t, ny, nx) float64.
    """
    U = np.asarray(usual, dtype=np.float64)
    out = U.copy()
    flags = np.asarray(flags, dtype=bool)
    if not flags.any():
        return out
    B = np.asarray(anchored, dtype=np.float64)
    if cutoff is not None:
        blends = blend_anchors(B, good, radius=radius, smooth=smooth)[0]
    for t in np.flatnonzero(flags):
        o = B[t] / B[t].mean()
        out[t] = (o if cutoff is None else band_mix(o, blends[t], cutoff, table)) * U[t].mean()
    return out


class NoiseWhitening:
    """
    Whiten the noise of frames whose noise is not white, and undo it on the restored object.

    The fit weighs every frequency by one noise level, taken from the frames' power beyond the cutoff. The noise of the
    CHROMIS 2026-05-09 narrow band is low-passed (by the resampling of the reduction): its power in band is 1.90-2.13
    times that beyond the cutoff, at 0.3 and 0.6 of the cutoff, the same in all 11 tunings (tile 1_1, step 44). A fit
    that takes the noise from beyond the cutoff sees too little of it in band, sharpens its PSFs to explain noise, and its
    filter passes it: at the bad step 44 the joint fit had 20200 times the usual fit's power at 0.4-0.7 of the cutoff,
    495 times with the frames whitened, and the grain of the maps was gone (2026-12-07). Whitened, the noise is flat
    and the fit's single level is right; the object is coloured back afterwards.

    The profile is the radial power of the frames minus their mean, Hann-windowed: take the burst of a step in bad
    seeing, where the frames differ from their mean by little more than the noise. Below `flat_below` of the cutoff the
    profile is held at its value there (the residual of the object would dominate it), so the large scales are not
    touched.

    Parameters
    ----------
    frames : np.ndarray
        (n_frames, ny, nx), one burst of the camera (one tuning).
    cutoff : float
        Diffraction cutoff of that camera in cycles per pixel.
    flat_below : float
        Below this fraction of the cutoff the filter is 1.
    bin_width : float
        Width of the radial bins of the profile, in units of the cutoff.
    """

    def __init__(self, frames, cutoff, flat_below=0.2, bin_width=0.02):
        x = np.asarray(frames, dtype=np.float64)
        if x.ndim != 3 or x.shape[0] < 2:
            raise ValueError(f"NoiseWhitening needs a burst (n_frames >= 2, ny, nx), got shape {x.shape}")
        self.cutoff, self.flat_below = float(cutoff), float(flat_below)
        x = x - x.mean(axis=0, keepdims=True)
        rho = _rho(x.shape[1:], cutoff)
        w = np.outer(np.hanning(x.shape[1]), np.hanning(x.shape[2]))
        p = (np.abs(np.fft.fft2(x * w)) ** 2).mean(axis=0)
        ib = (rho / bin_width).astype(int)
        cnt = np.bincount(ib.ravel())
        ok = cnt > 0
        self.centres = ((np.arange(cnt.size) + 0.5) * bin_width)[ok]
        self.profile = (np.bincount(ib.ravel(), p.ravel()) / np.maximum(cnt, 1))[ok]
        self._s_ref = float(np.interp(self.flat_below, self.centres, self.profile))
        self._h = {}

    def filter(self, shape):
        """The whitening filter on the Fourier grid of an image of this shape: sqrt(S(flat_below) / S(rho))."""
        shape = tuple(int(s) for s in shape)
        if shape not in self._h:
            rho = _rho(shape, self.cutoff)
            s = np.where(rho < self.flat_below, self._s_ref, np.interp(rho, self.centres, self.profile))
            self._h[shape] = np.sqrt(self._s_ref / s)
        return self._h[shape]

    def apply(self, frames):
        """The frames whitened, each about its own mean (float32)."""
        x = np.asarray(frames, dtype=np.float64)
        m = x.mean(axis=(-1, -2), keepdims=True)
        return (np.real(np.fft.ifft2(np.fft.fft2(x - m) * self.filter(x.shape[-2:]))) + m).astype(np.float32)

    def undo(self, image):
        """An image restored from whitened frames, coloured back (any size: the filter is rebuilt on its grid)."""
        o = np.asarray(image, dtype=np.float64)
        m = o.mean(axis=(-1, -2), keepdims=True)
        return np.real(np.fft.ifft2(np.fft.fft2(o - m) / self.filter(o.shape[-2:]))) + m


def narrowband_object(wb_frames, nb_frames, config, anchor=None, weight=30.0, transfer=None, modes_in=None, scale=None, whitening=None,
                      patch=128, stride=64, unpatchify_apodization=6, n_iterations=10, simultaneous_sequences=25, seed=0,
                      prior_mean=None, prior_variance=None, psf_error=0.0):
    """
    The narrow-band object of one burst restored with the PSFs of the wide-band frames taken with it, fitted with an
    anchor.

    The wide-band frames are fitted alone, with the anchor (Deconvolution.add_anchor) when one is given; their PSFs,
    the KL modes scaled by `scale` (the ratio of the wavelengths, wide over narrow), restore the narrow-band frames with
    the modes fixed. This is the narrow band of a flagged step in hybrid: at the bad steps of CHROMIS 2026-05-09 (K core,
    165 wide-band frames, 11 tunings of 15 frames) the wide band of each tuning's 15 frames, anchored on the blend of
    its good neighbours, gave the PSFs, and the K from them, mixed per band with the blend of the neighbours' K, brought
    steps 43-46 from 0.237-0.277 to 0.299-0.315 in contrast (sunspot tile; 2026-12-07/08).

    Parameters
    ----------
    wb_frames, nb_frames : np.ndarray
        (n_frames, N, N) taken together, each frame divided by its mean.
    config : dict
        Configuration of Deconvolution with object1 the wide band and object2 the narrow band.
    anchor : np.ndarray, optional
        (m, m) wide-band anchor on the restored object's grid (m = N - 2 * unpatchify_apodization), e.g. blend_anchors.
    weight : float
        Weight of the anchor in equivalent frames.
    transfer : np.ndarray, optional
        (n_patches, patch, patch) the anchor's transfer in the patches of this fit (blend_transfers); by default the
        diffraction OTF (Deconvolution.add_anchor).
    modes_in : torch.Tensor, optional
        (n_patches, n_frames, n_modes) start of the wide-band modes, e.g. those of a fit of the whole step sliced to
        these frames.
    scale : float, optional
        Factor from the wide-band modes to the narrow-band ones; by default the wide-band wavelength over the narrow one.
    whitening : NoiseWhitening, optional
        Whitening of the narrow-band noise: the frames are whitened before the fit and the object coloured back.
    prior_mean, prior_variance, psf_error : optional
        A Gaussian-process prior on the narrow-band object (Deconvolution.add_object_prior): the mean (m, m) on the
        restored object's grid, e.g. the flow blend of the good steps' narrow band (blend_anchors); its variance on the
        Fourier grid of a patch (prior_variance_at of prior_variance on those steps); the model error of the frozen PSFs
        counted as noise (psf_error_by_snr). With whitening, the mean is whitened and the variance multiplied by the
        filter squared. On CHROMIS 2026-05-09 tile 4_1, Ca II K core, good steps blurred with the PSFs of other steps
        (2026-12-10/11, semi-synthetic hold-out): with psf_error 0 the prior beat the blend and the plain fit where the
        PSFs came from steps at 0.4-1.2 of the median SNR (0.080 / 0.046 against 0.090 / 0.086 and 0.101 / 0.051); from
        steps at 0.04-0.12 the frames carried nothing reliable, and psf_error 10 gave the blend (0.083).
    patch, stride, unpatchify_apodization, n_iterations, simultaneous_sequences, seed :
        As restore_series (n_iterations of LBFGS for the wide band).

    Returns
    -------
    dict
        object (m, m) the narrow band; wb_object (m, m) the wide band of the anchored fit; modes the wide-band modes
        (n_patches, n_frames, n_modes) and nb_modes those the narrow band was restored with.
    """
    import torchmfbd

    wb = np.asarray(wb_frames, dtype=np.float32)
    nb = np.asarray(nb_frames, dtype=np.float32)
    if wb.shape != nb.shape or wb.ndim != 3:
        raise ValueError(f"wide band {wb.shape} and narrow band {nb.shape}: expected the same (n_frames, N, N)")
    if 'object2' not in config:
        raise ValueError("narrowband_object needs object2 (the narrow band) in the configuration")
    N = wb.shape[-1]
    m = N - 2 * unpatchify_apodization
    if scale is None:
        scale = float(config['object1']['wavelength']) / float(config['object2']['wavelength'])
    cfg_wb = copy.deepcopy(config)
    cfg_wb.pop('object2')
    cfg_nb = copy.deepcopy(config)
    cfg_nb['object1'] = copy.deepcopy(config['object2'])
    cfg_nb.pop('object2')
    cfg_nb['annealing']['type'] = 'none'
    cfg_nb['optimization']['lr_modes'] = 0.0

    P4 = torchmfbd.Patchify4D()

    def patches(x):
        return P4.patchify(torch.tensor(np.ascontiguousarray(x, dtype=np.float32))[None], patch_size=patch, stride_size=stride,
                           flatten_sequences=True)

    def unp(o):
        L = o.shape[0]
        return np.squeeze(P4.unpatchify(o.reshape(L, 1, patch, patch).cpu().float()[:, 0][:, None], apodization=unpatchify_apodization,
                                        weight_type="cosine", weight_params=30).numpy())

    d = torchmfbd.Deconvolution(json.loads(json.dumps(cfg_wb)))
    torch.manual_seed(seed)
    d.add_frames(patches(wb), id_object=0, id_diversity=0, diversity=0.0)
    d.set_neighbours(P4.neighbours())
    if anchor is not None:
        a = np.asarray(anchor, dtype=np.float64)
        if a.shape != (m, m):
            raise ValueError(f"anchor of shape {a.shape}: expected ({m}, {m}), the restored object's grid")
        d.add_anchor(patches(np.pad(a / a.mean(), unpatchify_apodization, mode="reflect")[None])[:, 0], weight=weight, transfer=transfer)
    kw = dict(modes_in=modes_in) if modes_in is not None else {}
    d.deconvolve(infer_object=False, optimizer='lbfgs', simultaneous_sequences=simultaneous_sequences, n_iterations=n_iterations, **kw)
    modes = d.modes.detach().clone()
    wb_obj = unp(d.obj[0])
    del d
    if not torch.isfinite(modes).all():
        raise FloatingPointError("narrowband_object: the wide-band fit returned non-finite modes")

    x = whitening.apply(nb) if whitening is not None else nb
    dn = torchmfbd.Deconvolution(json.loads(json.dumps(cfg_nb)))
    torch.manual_seed(seed)
    dn.add_frames(patches(x), id_object=0, id_diversity=0, diversity=0.0)
    dn.set_neighbours(P4.neighbours())
    if prior_mean is not None:
        pm = np.asarray(prior_mean, dtype=np.float64)
        if pm.shape != (m, m):
            raise ValueError(f"prior_mean of shape {pm.shape}: expected ({m}, {m}), the restored object's grid")
        if prior_variance is None:
            raise ValueError("a narrow-band prior needs prior_variance (series.prior_variance_at)")
        pm = np.pad(pm / pm.mean(), unpatchify_apodization, mode="reflect")
        C = np.asarray(prior_variance, dtype=np.float64)
        if whitening is not None:                   # the prior where the frames are: the mean whitened, its variance with it
            pm = whitening.apply(pm[None])[0]
            C = C * whitening.filter(C.shape[-2:]) ** 2
        dn.add_object_prior(patches(pm[None])[:, 0], C.astype(np.float32), psf_error=psf_error)
    nb_modes = modes * scale
    dn.deconvolve(infer_object=False, optimizer='adam', simultaneous_sequences=simultaneous_sequences, n_iterations=1, modes_in=nb_modes)
    o = unp(dn.obj[0]).astype(np.float64)
    del dn
    if whitening is not None:
        o = whitening.undo(o)
    return dict(object=o, wb_object=wb_obj, modes=modes, nb_modes=nb_modes)


def psf_error_by_snr(snr, ratio=0.25, value=10.0):
    """
    The psf_error of a narrow-band prior (narrowband_object) for each step of a series: `value` where the step's
    wide-band SNR (snr_flags) is below `ratio` times the median, 0 elsewhere.

    With PSFs as poor as those of the worst steps (patches moved 7-12 px, a broad halo), the per-patch model misses the
    light the halo brings from outside the patch, and the frames pull the object off the truth whatever the prior's
    variance; counted as noise, that error lets the prior take over. Measured on CHROMIS 2026-05-09 tile 4_1, Ca II K
    core (2026-12-11): the best psf_error was 10 for PSFs of steps at 0.04-0.12 of the median SNR and 0 at 0.4-1.2.

    Parameters
    ----------
    snr : array-like
        (n_t,) the SNR of each step (snr_flags).
    ratio : float
        Below this fraction of the median the frames are not trusted.
    value : float
        The psf_error there.

    Returns
    -------
    np.ndarray
        (n_t,) psf_error per step.
    """
    s = np.asarray(snr, dtype=np.float64)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError(f"snr: expected a finite 1-d array, got shape {s.shape}")
    return np.where(s < ratio * np.median(s), float(value), 0.0)


def change_spectrum(images, good, config, band=(0.05, 0.3), step=58):
    """
    The power of the change between consecutive steps of a series, per frequency, for the spectral time weight
    (Deconvolution.set_change_spectrum, restore_series(change_spectrum=...)).

    Measured from restorations without time term (the usual fit) of the good steps: P_O(f), the power of their windowed
    patches, and the fraction r(f) of it that changes between consecutive good steps. The restorations carry noise
    and their filter at high frequencies, so r is fitted as (f / f0)^2 in `band` (of the cutoff), where it is small and
    the noise does not count, and P_delta = 2 min((f / f0)^2, 1) P_O. The f^2 is what small displacements of the
    structure give: on a synthetic 8542 series the change of the truth followed it at 0.05-0.5 of the cutoff
    (f0 0.65), and the usual fits gave f0 0.50-0.56 (8542: 0.85) (2026-12-08).

    Parameters
    ----------
    images : array-like
        (n_t, n, n) restorations of the series without time term.
    good : sequence of int
        The good steps (good_steps); pairs of consecutive good steps measure the change.
    config : dict
        The configuration of the fit: images.n_pixel (the patch), images.apodization_border (its window) and the
        cutoff (cutoff_frequency).
    band : tuple of float
        Frequencies of the fit of f0, in units of the cutoff.
    step : int
        Step between the patches cut from each image.

    Returns
    -------
    dict
        rho (frequencies, in units of the cutoff), p (P_delta, in the units of Deconvolution.set_change_spectrum),
        f0, pairs (the number of pairs).
    """
    images = np.asarray(images, dtype=np.float64)
    good = sorted(int(g) for g in good)
    pairs = [(t, t + 1) for t in good if t + 1 in good]
    if not pairs:
        raise ValueError("change_spectrum needs two consecutive good steps")
    P = int(config['images']['n_pixel'])
    ap = int(config['images'].get('apodization_border', 0))
    if images.shape[-1] < P or images.shape[-2] < P:
        raise ValueError(f"images of {images.shape[-2:]} are smaller than the patch ({P})")
    w1 = np.ones(P)
    if ap > 0:
        hw = np.hanning(2 * ap); w1[:ap] = hw[:ap]; w1[-ap:] = hw[-ap:]
    W = np.outer(w1, w1)
    rho = _rho((P, P), cutoff_frequency(config))
    corners = [(y, x) for y in range(0, images.shape[-2] - P + 1, step) for x in range(0, images.shape[-1] - P + 1, step)]
    po, pd = np.zeros((P, P)), np.zeros((P, P))
    for t in good:
        a = images[t] / images[t].mean()
        for y, x in corners:
            q = a[y:y + P, x:x + P]
            po += np.abs(np.fft.fft2((q - q.mean()) * W, norm='ortho'))**2
    for t, u in pairs:
        a, c = images[t] / images[t].mean(), images[u] / images[u].mean()
        for y, x in corners:
            pd += np.abs(np.fft.fft2((a[y:y + P, x:x + P] - c[y:y + P, x:x + P]) * W, norm='ortho'))**2
    po /= len(good) * len(corners)
    pd /= len(pairs) * len(corners)
    edges = np.linspace(0.0, float(rho.max()) + 1e-9, int(np.ceil(rho.max() / 0.025)) + 1)
    cen, pob, pdb = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rho >= lo) & (rho < hi)
        if np.any(m):
            cen.append(0.5 * (lo + hi)); pob.append(po[m].mean()); pdb.append(pd[m].mean())
    cen, pob, pdb = np.array(cen), np.array(pob), np.array(pdb)
    m = (cen > band[0]) & (cen < band[1]) & (pdb > 0)
    if not np.any(m):
        raise ValueError(f"change_spectrum: no frequency in band {band}")
    f0 = float(np.sqrt(np.median(cen[m]**2 * 2 * pob[m] / pdb[m])))
    p = 2 * np.minimum((cen / f0)**2, 1.0) * pob
    p[0] = p[1]                                     # the mean, removed from every patch
    p = np.maximum(p, 1e-30)
    return dict(rho=cen, p=p, f0=f0, pairs=len(pairs))


def restore_series(frames, config, anchors, weights, plan=None, patch=128, stride=64, unpatchify_apodization=6,
                   simultaneous_sequences=100, n_iterations=10, optimizer="lbfgs", seed=0, sigma=None, window_done=None, windows=None,
                   map=map, transfers=None, change_spectrum=None):
    """
    Restore a time series in windows of consecutive steps, with the time term and an anchor per step.

    Parameters
    ----------
    frames : np.ndarray or list
        (n_t, n_frames, N, N) for one object, or a list with one such array per object (object 0 first: the anchors
        and the selection of the frames belong to it; the others share its PSFs through the fit, as in add_frames).
        Each frame filled and divided by its mean.
    config : dict
        Configuration of Deconvolution with the time term (optimization.filter_loss wiener_time).
    anchors : np.ndarray
        (n_t, m, m) anchors of object 0 on the grid of the restored object (m = N - 2 * unpatchify_apodization), each
        divided by its mean (blend_anchors).
    weights : array-like
        (n_t,) weight of each step's anchor in equivalent frames (anchor_weights).
    plan : list of (int, int), optional
        Window of each step (plan_time_windows); by default from the SNR of the first 15 frames of each step.
    patch, stride : int
        Patches of the fit and their step (Patchify4D).
    simultaneous_sequences, n_iterations, optimizer, seed :
        As Deconvolution.deconvolve; the seed is set before each window.
    sigma : float, optional
        Noise of the frames, as add_frames (estimated from the frames by default).
    window_done : callable, optional
        window_done(s0, nw, objects, deconvolution) after each window, in the process that fitted it, e.g. to save it
        (objects: list per object of (nw, m, m) arrays).
    windows : list of (int, int), optional
        Fit only these windows of the plan (the others are skipped and missing from the result).
    map : callable
        map(fit, starts, lengths) that runs the fits of the windows, as in assemble_time_windows: the built-in map one
        after another, or a SharedFolderMap to share them among the GPUs of several machines (each process that runs
        the same call on the same folder takes the windows nobody has taken, and every one returns the whole series).
    transfers : np.ndarray, optional
        (n_t, n_patches, patch, patch) the transfer of each step's anchor in the patches of this fit (blend_transfers
        of the object_gain of usual fits with the same patch and stride); by default the diffraction OTF. Anchors made
        of usual restorations need it (Deconvolution.add_anchor).
    change_spectrum : dict, optional
        rho, p (and optionally cap) of change_spectrum: the time term weighted per frequency by the change of the Sun
        between steps (Deconvolution.set_change_spectrum), with filter_loss wiener_time. By default the configured
        lambda at every frequency.

    Returns
    -------
    dict
        objects (list per object of (n_t, m, m), only with all windows), plan, snr, windows (s0, nw) -> objects.
    """
    import copy
    import json
    import torchmfbd
    from .time_windows import plan_time_windows, unique_windows
    from .noise import step_snr

    fr = list(frames) if isinstance(frames, (list, tuple)) else [frames]
    n_t, _, N, _ = np.asarray(fr[0]).shape
    m = N - 2 * unpatchify_apodization
    anchors = np.asarray(anchors)
    weights = np.asarray(weights, dtype=np.float64)
    if anchors.shape != (n_t, m, m):
        raise ValueError(f"anchors of shape {anchors.shape}: expected ({n_t}, {m}, {m}), the restored object's grid")
    if weights.shape != (n_t,):
        raise ValueError(f"weights of shape {weights.shape}: expected ({n_t},)")
    if transfers is not None:
        transfers = torch.as_tensor(np.asarray(transfers, dtype=np.float32))

    P4 = torchmfbd.Patchify4D()

    def patches(x):
        return P4.patchify(torch.tensor(x)[None], patch_size=patch, stride_size=stride, flatten_sequences=True)

    def unp(o):
        L = o.shape[0]
        return np.squeeze(P4.unpatchify(o.reshape(L, 1, patch, patch).cpu().float()[:, 0][:, None], apodization=unpatchify_apodization,
                                        weight_type="cosine", weight_params=30).numpy())

    snr = None
    if plan is None:
        f = np.fft.fftfreq(N)
        rho = np.hypot(*np.meshgrid(f, f, indexing="ij")) / cutoff_frequency(config)
        snr = step_snr(torch.tensor(np.asarray(fr[0])[:, :15]).double(), torch.tensor(rho)).numpy()
        plan = plan_time_windows(snr)
    plan = [tuple(int(v) for v in p) for p in plan]

    # The anchors as patches of the fit, padded back to the frames' grid
    off = unpatchify_apodization
    DR = []
    for t in range(n_t):
        Ww = anchors[t].astype(np.float64)
        DR.append(patches(np.pad(Ww / Ww.mean(), off, mode="reflect")[None].astype(np.float32)).float()[:, 0])
    if transfers is not None and tuple(transfers.shape) != (n_t, *DR[0].shape):
        raise ValueError(f"transfers of shape {tuple(transfers.shape)}: expected ({n_t}, {DR[0].shape[0]}, {patch}, {patch}), the patches of the fit")

    def fit_window(s0, nw):
        d = torchmfbd.Deconvolution(json.loads(json.dumps(copy.deepcopy(config))))
        torch.manual_seed(seed)
        for i, x in enumerate(fr):
            pw = torch.stack([patches(np.asarray(x[s0 + k])) for k in range(nw)], dim=1)       # (L, nw, K, n, n)
            d.add_frames(pw, id_object=i, id_diversity=0, diversity=0.0, sigma=sigma)
        d.set_neighbours(P4.neighbours())
        if change_spectrum is not None:
            d.set_change_spectrum(change_spectrum['rho'], change_spectrum['p'], **({'cap': change_spectrum['cap']} if 'cap' in change_spectrum else {}))
        tr = None if transfers is None else torch.stack([transfers[s0 + k] for k in range(nw)], dim=1)
        d.add_anchor(torch.stack([DR[s0 + k] for k in range(nw)], dim=1), weight=np.broadcast_to(weights[s0:s0 + nw], (DR[0].shape[0], nw)),
                     transfer=tr)
        d.deconvolve(infer_object=False, optimizer=optimizer, simultaneous_sequences=simultaneous_sequences, n_iterations=n_iterations)
        objs = [np.stack([unp(d.obj[i][:, k]) for k in range(nw)]) for i in range(len(fr))]
        if window_done is not None:
            window_done(s0, nw, objs, d)
        del d
        return objs

    todo = [(int(s0), int(nw)) for s0, nw in (windows if windows is not None else unique_windows(plan))]
    out = dict(zip(todo, map(fit_window, [s0 for s0, _ in todo], [nw for _, nw in todo])))

    res = dict(plan=plan, snr=snr, windows=out)
    if all(p in out for p in plan):
        res["objects"] = [np.stack([out[plan[t]][i][t - plan[t][0]] for t in range(n_t)]) for i in range(len(fr))]
    return res


def prior_variance(images, good, config, max_gap=10, step=58, law_band=(0.05, 0.4), bin_width=0.025):
    """
    How far a step is from the flow blend of two good neighbours, per frequency and gap: the variance of the prior of
    restore_gp (Deconvolution.add_object_prior).

    For every good step t and every pair of other good steps b < t < a with a - b <= max_gap, the power of
    (image_t - blend of b and a at t) in the patches of the fit (n_pixel of the configuration, the library's window,
    every `step` px), averaged per gap and per radial bin; the variance at a gap not measured is a line in the gap fitted
    to those measured (weighted by their number of pairs). Measured on the restorations themselves: it carries their own
    error, so it is a little wider than the Sun's (on synthetic series an exact variance did no better, 2026-12-08).
    The object's own power, a power law fitted in law_band of the cutoff, is the variance where the blend carries no
    information: the restorations have almost none beyond ~0.5 (1-2 % of the law at 0.5 on synthetic 8542 series).

    Parameters
    ----------
    images : array-like
        (n_t, ny, nx) restorations of the series (e.g. the series of restore_series), the mean's source.
    good : sequence of int
        The good steps.
    config : dict
        Configuration of the fit (images.n_pixel, images.apodization_border, the cutoff).
    max_gap : int
        Largest gap a - b measured.
    step : int
        Step between the patches.
    law_band : tuple of float
        Band of the power-law fit of the object's power, in units of the cutoff.
    bin_width : float
        Width of the radial bins, in units of the cutoff.

    Returns
    -------
    dict
        rho (bin centres, cutoff units), gaps (measured), table (n_gaps, n_bins), coef (2, n_bins: the line in the gap),
        power (the object's power per bin), law (the power law per bin), slope; all in object units (npix^2 times the
        ortho power of the windowed patch). Use prior_variance_at for one gap on a patch grid.
    """
    I = np.asarray(images, dtype=np.float64)
    I = I / I.mean(axis=(-1, -2), keepdims=True)
    good = sorted(int(g) for g in good)
    P = int(config['images']['n_pixel'])
    ap = int(config['images'].get('apodization_border', 0))
    w1 = np.ones(P)
    if ap > 0:
        hw = np.hanning(2 * ap); w1[:ap] = hw[:ap]; w1[-ap:] = hw[-ap:]
    W = np.outer(w1, w1)
    rho = _rho((P, P), cutoff_frequency(config))
    ib = (rho / bin_width).astype(int)
    nb = int(ib.max()) + 1
    cnt = np.maximum(np.bincount(ib.ravel(), minlength=nb), 1)
    cen = (np.arange(nb) + 0.5) * bin_width

    def power(x):
        acc, n = np.zeros(nb), 0
        for y in range(0, x.shape[0] - P + 1, step):
            for xx in range(0, x.shape[1] - P + 1, step):
                q = x[y:y + P, xx:xx + P]
                a = np.abs(np.fft.fft2((q - q.mean()) * W, norm='ortho'))**2
                acc += np.bincount(ib.ravel(), a.ravel(), nb) / cnt; n += 1
        return P * P * acc / n

    acc = {}
    for t in good:
        for b in [g for g in good if g < t]:
            for a in [g for g in good if g > t and g - b <= max_gap]:
                A, _ = blend_anchors(I[[b, t, a]], [0, 2])
                acc.setdefault(a - b, []).append(power(I[t] - A[1] / A[1].mean()))
    if not acc:
        raise ValueError("prior_variance needs a good step between two other good steps")
    gaps = sorted(acc)
    table = np.stack([np.mean(acc[g], 0) for g in gaps])
    wts = np.sqrt(np.array([len(acc[g]) for g in gaps], float))
    G = np.array(gaps, float)
    if len(gaps) > 1:
        coef = np.linalg.lstsq(np.stack([np.ones_like(G), G], 1) * wts[:, None], table * wts[:, None], rcond=None)[0]
    else:
        coef = np.stack([table[0], np.zeros(nb)])
    pw = np.mean([power(I[t]) for t in good], 0)
    m = (cen > law_band[0]) & (cen < law_band[1]) & (pw > 0)
    c = np.polyfit(np.log(cen[m]), np.log(pw[m]), 1)
    law = np.exp(np.polyval(c, np.log(np.maximum(cen, bin_width))))
    return dict(rho=cen, gaps=np.array(gaps), table=table, coef=coef, power=pw, law=law, slope=float(c[0]), bin_width=bin_width,
                n_pixel=P, cutoff=cutoff_frequency(config))


def prior_variance_at(pv, gap, informed=0.8, max_rho=0.4):
    """
    The prior variance of prior_variance `pv` for a mean blended over `gap` steps, on the Fourier grid of a patch:
    (variance, uninformed), both (n_pixel, n_pixel). The variance is the measured one (the line in the gap where that gap
    was not measured), replaced by the object's power law where the blend carries no information: where the variance
    reaches `informed` times the object's power, or beyond max_rho of the cutoff.
    """
    gaps = list(pv["gaps"])
    v = pv["table"][gaps.index(gap)] if gap in gaps else np.maximum(pv["coef"][0] + pv["coef"][1] * gap, pv["table"].min(0))
    v = np.where((v / np.maximum(pv["power"], 1e-30) > informed) | (pv["rho"] > max_rho), pv["law"], v)
    P = pv["n_pixel"]
    ib = np.minimum((_rho((P, P), pv["cutoff"]) / pv["bin_width"]).astype(int), len(v) - 1)
    return v[ib], pv["law"][ib]


def restore_gp(frames, config, images, good, flags=None, transfers=None, psf_error=1.0, max_gap=10, patch=128, stride=64,
               unpatchify_apodization=6, n_iterations=10, sigma=None, seed=0, window_noise=False, map=map):
    """
    Every step of a series restored alone with a Gaussian-process prior (experimental): the flow blend of the good
    neighbours of `images` as the mean, their measured departure as the variance (prior_variance), the PSFs fitted with
    the evidence, and at the flagged steps the error of the fitted PSFs as noise (Deconvolution.add_object_prior).

    Measured on synthetic 16-step series with a truth (4 seeds, 4 steps at D/r0 12; images the series of
    examples/spot_8542_anchor; transfers the usual fits' gains; flags of flag_steps, which found the 4 bad steps in every
    seed; 2026-12-08/09): bad steps 0.225 against 0.245 for that series, good steps 0.202 against 0.200. The same with the
    plain flow blend at the flagged steps gave 0.222 at the bad steps.

    Parameters
    ----------
    frames : np.ndarray
        (n_t, n_frames, N, N) one object, each frame divided by its mean.
    config : dict
        Configuration of the fit: filter_loss wiener, the joint loss (the time term is not used).
    images : np.ndarray
        (n_t, m, m) restorations of the series the mean is blended from, m = N - 2 unpatchify_apodization.
    good : sequence of int
        The good steps (sources of the means and of the variance).
    flags : array-like of bool, optional
        Steps whose PSFs are not trusted (psf_error there, 0 elsewhere); none by default.
    transfers : np.ndarray, optional
        (n_t, n_patches, patch, patch) the gain of `images` blended as the means (blend_transfers): the mean is undone
        of it. Without it the mean is taken as it is.
    psf_error : float
        r at the flagged steps.
    max_gap, patch, stride, unpatchify_apodization, n_iterations, sigma, seed, map :
        As prior_variance and restore_series.
    window_noise : bool
        As Deconvolution.add_object_prior.

    Returns
    -------
    np.ndarray
        (n_t, m, m) the objects.
    """
    import torchmfbd

    frames = np.asarray(frames)
    n_t, _, N, _ = frames.shape
    m = N - 2 * unpatchify_apodization
    I = np.asarray(images, dtype=np.float64)
    if I.shape != (n_t, m, m):
        raise ValueError(f"images of shape {I.shape}: expected ({n_t}, {m}, {m})")
    good = sorted(int(g) for g in good)
    flags = np.zeros(n_t, bool) if flags is None else np.asarray(flags, bool)
    if config['optimization'].get('filter_loss') != 'wiener' or config['optimization'].get('loss_type', 'joint') != 'joint':
        raise ValueError("restore_gp needs filter_loss wiener and the joint loss")
    cfg = json.loads(json.dumps(copy.deepcopy(config)))
    cfg['optimization']['half_spectrum'] = False
    cfg['regularization'] = {k: v for k, v in cfg.get('regularization', {}).items() if not k.startswith('time')}
    cfg['images']['n_pixel'] = patch
    pv = prior_variance(I, good, cfg, max_gap=max_gap)
    means, info = blend_anchors(I / I.mean(axis=(-1, -2), keepdims=True), good)
    P4 = torchmfbd.Patchify4D()

    def patches(x):
        return P4.patchify(torch.tensor(np.ascontiguousarray(x, dtype=np.float32))[None], patch_size=patch, stride_size=stride,
                           flatten_sequences=True)

    def one(t):
        b, a = int(info['src_b'][t]), int(info['src_a'][t])
        gap = (a - b) if (b >= 0 and a >= 0) else 2 * abs(t - (a if b < 0 else b))
        C, U = prior_variance_at(pv, gap)
        d = torchmfbd.Deconvolution(copy.deepcopy(cfg))
        torch.manual_seed(seed)
        d.add_frames(patches(frames[t]), id_object=0, id_diversity=0, diversity=0.0, sigma=sigma)
        d.set_neighbours(P4.neighbours())
        mu = np.pad(means[t] / means[t].mean(), unpatchify_apodization, mode='reflect')
        d.add_object_prior(patches(mu)[:, 0], C, transfer=None if transfers is None else transfers[t], uninformed=U,
                           psf_error=psf_error if flags[t] else 0.0, evidence=True, window_noise=window_noise)
        d.deconvolve(infer_object=False, optimizer='lbfgs', simultaneous_sequences=P4.n_patches, n_iterations=n_iterations)
        o = np.squeeze(P4.unpatchify(d.obj[0].cpu()[:, None], apodization=unpatchify_apodization, weight_type='cosine',
                                     weight_params=30).numpy())
        return o

    return np.stack(list(map(one, range(n_t))))


def snr_flags(frames, config, ratio=0.25, n_frames=15, verbose=True):
    """
    The good and the bad steps of a series by each step's own signal-to-noise ratio (noise.step_snr on its first n_frames
    frames): a step is bad when its SNR is below `ratio` times the median of the series.

    Unlike flag_steps, which compares a step's usual fit with the blend of its good neighbours, this does not depend on how
    much the Sun changes between steps. On synthetic 16-step series with a block of 4 steps at D/r0 12 (2026-12-09, 4 seeds,
    two truths: the 8542 best frames and CHROMIS restorations), it found exactly the bad steps every time (SNR of the good
    steps at least 8.1, of the bad at most 5.2), where flag_steps missed bad steps and flagged good ones on the CHROMIS truth. The
    series of examples/spot_8542_anchor with the flow blend of its good neighbours at these steps (hybrid(series, blend,
    flags, good)) was the best recipe on both: bad steps 0.230 / 0.239 against 0.262 / 0.318 for the series alone, good
    steps unchanged. Those runs flagged at half the median; on real data that flags too much: on the 8542 example steps 6, 16,
    17, 45, 47 and 48 (median SNR 295; only 16, at 4.2, is clearly bad), on CHROMIS 4_1 and 1_2 also step 47, which the seeing
    proxy calls good. A quarter of the median (the default) flags 16 and 47 on the 8542 example and 43-46 on CHROMIS, as the seeing
    proxy, and still found every D/r0 12 step of the synthetic blocks of 4 and 6 with no good step flagged; with many bad steps
    the median falls, and in one seed of the block of 6 the threshold was only 1.01 times the SNR of a bad step (0.2 of the median
    missed it). Steps at D/r0 8 (SNR 0.2-0.6 of the median) are left to the series. Read the steps it reports.

    Parameters
    ----------
    frames : array-like
        (n_t, n_frames, N, N) one object, each frame divided by its mean.
    config : dict
        Configuration of the fit (the cutoff).
    ratio : float
        A step is bad below ratio times the median SNR.
    n_frames : int
        Frames of each step the SNR is measured on.
    verbose : bool
        Print the median SNR, the threshold and the flagged steps with their SNR.

    Returns
    -------
    snr : np.ndarray
        (n_t,) the SNR of each step.
    good : list of int
        The steps at or above the threshold.
    flags : np.ndarray
        (n_t,) bool, the steps below it.
    """
    from .noise import step_snr

    x = np.asarray(frames)
    if x.ndim != 4:
        raise ValueError(f"frames of shape {x.shape}: expected (n_t, n_frames, N, N)")
    if not ratio > 0:
        raise ValueError(f"ratio must be > 0, got {ratio}")
    fy, fx = np.fft.fftfreq(x.shape[-2]), np.fft.fftfreq(x.shape[-1])
    rho = np.hypot(*np.meshgrid(fy, fx, indexing="ij")) / cutoff_frequency(config)
    snr = step_snr(torch.tensor(x[:, :n_frames]).double(), torch.tensor(rho)).numpy()
    flags = snr < ratio * np.median(snr)
    if verbose:
        bad = ", ".join(f"{t} ({snr[t]:.3g})" for t in np.flatnonzero(flags)) or "none"
        print(f"snr_flags: median SNR {np.median(snr):.3g}, threshold {ratio * np.median(snr):.3g} ({ratio} of it); bad steps: {bad}")
    return snr, [int(t) for t in np.flatnonzero(~flags)], flags
