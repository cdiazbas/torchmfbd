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

Measured on the CHROMIS 2026-05-09 wide-band series (2026-12-05/06; 25 tiles of 512 px, 50 steps at 4.58 s, 55 of 165
frames per step, T4): on a tile with a sunspot the worst steps went from contrast 0.137 (usual fit) to 0.203 (step 44),
against 0.195 with the time term and no anchor; over the field, the bad steps 0.194 -> 0.219, the good steps 0.225 ->
0.231 (dead-pixel areas left out). Against the time term alone the good steps lose a little (step 40 of that tile 0.237
-> 0.231). An anchor warped onto the step's own soft restoration (an optical flow of 10 px on the worst steps) tore the
granulation and made the bad steps worse than no anchor at all: the flow must come from the good steps only.
"""
import numpy as np
import torch
from scipy.ndimage import binary_dilation, find_objects, gaussian_filter, label

__all__ = ['fill_dead_pixels', 'select_frames', 'good_steps', 'blend_anchors', 'anchor_gate', 'anchor_weights',
           'cutoff_frequency', 'restore_series']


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


def restore_series(frames, config, anchors, weights, plan=None, patch=128, stride=64, unpatchify_apodization=6,
                   simultaneous_sequences=100, n_iterations=10, optimizer="lbfgs", seed=0, sigma=None, window_done=None, windows=None,
                   map=map):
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

    def fit_window(s0, nw):
        d = torchmfbd.Deconvolution(json.loads(json.dumps(copy.deepcopy(config))))
        torch.manual_seed(seed)
        for i, x in enumerate(fr):
            pw = torch.stack([patches(np.asarray(x[s0 + k])) for k in range(nw)], dim=1)       # (L, nw, K, n, n)
            d.add_frames(pw, id_object=i, id_diversity=0, diversity=0.0, sigma=sigma)
        d.set_neighbours(P4.neighbours())
        d.add_anchor(torch.stack([DR[s0 + k] for k in range(nw)], dim=1), weight=np.broadcast_to(weights[s0:s0 + nw], (DR[0].shape[0], nw)))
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
