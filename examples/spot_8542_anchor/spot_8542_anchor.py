"""The 8542 sequence of spot_8542_time restored with anchors (torchmfbd.series).

Bad steps of a series are restored from their own frames, held by an anchor: an image of the object at the time of the
burst, the flow blend of the nearest good steps, which enters the fit as one more frame seen through the filter of the
usual restorations it is made of (their object_gain, blended as the anchor: blend_transfers).
The wide-band and narrow-band objects are fitted together, so the narrow band gets the PSFs the anchor selected.

1. Every step on its own, without anchor and without time (the usual fit): the source of the anchors, and the gain of
   its filter.
2. The good steps (usual contrast above the median), one anchor per step blended from them, its transfer, gate and
   weight; no anchor at a good step whose anchor comes from more than 2 steps away (drop_far_anchors).
3. The series in windows of 5 steps with the time term and the anchors (restore_series), and, for comparison, the same
   with every anchor weight 0 (the time term alone). The time term is weighted per frequency by how much the Sun
   changes between consecutive good steps (change_spectrum), and has the object's own prior (object_prior in the yaml).
4. The series as kept (departure, flag_steps, hybrid): the usual fit at every step that departs from the blend of its
   good neighbours no more than the good steps do, the anchored one where it departs more; the narrow band on the flags
   of the wide band, mixed per band with the blend of its neighbours.
5. The series with the blend at the steps of low SNR (snr_flags, hybrid): the series with anchors at every step whose
   burst has at least a quarter of the median SNR, and at the others the flow blend of that series at the steps above
   it, in both channels on the flags of the wide band. On synthetic series with a truth this was the best of what was
   tried (docs: lessons).

Writes reconstruction_anchor.h5 (objects of both runs, the usual fit and both kept series, anchors, weights,
departures, flags, the SNR of each step) and anchor_contrast.png.
Needs sequence_8542_npix256_aligned.h5 in this folder, as spot_8542_time.

Several GPUs, on one or several machines: with WORKDIR set to a folder every machine sees, the windows of both series
are shared through torchmfbd.SharedFolderMap. Start the script once per GPU, on any machine,

    WORKDIR=/shared/anchor_8542 CUDA_VISIBLE_DEVICES=2 python spot_8542_anchor.py
    WORKDIR=/shared/anchor_8542 CUDA_VISIBLE_DEVICES=3 python spot_8542_anchor.py

each process takes the windows nobody has taken and every one writes the same result (to a name of its own, so they do
not overwrite each other's file). The usual fit, which the anchors need, is shared in the same way, one step per fit.
Starting the script again resumes: what is in WORKDIR is not computed again. All GPUs of one type: the same window
differs by a few per cent between a T4 and a V100S.

On two T4 sharing the windows (2026-12-08): the usual fit of the 49 steps 98 s, each series 16 windows in 200 s. 24
good steps; anchor weight 30 on all but steps 13 and 19 (gate) and 23 and 46 (anchored from afar); the change between
good steps has f0 0.85 of the cutoff (16 pairs). Wide-band contrast, mean over the steps / good steps / the very bad
step 16: 0.124 / 0.130 / 0.097 (usual fit), 0.123 / 0.128 / 0.094 (time term), 0.126 / 0.129 / 0.114 (time term +
anchors); narrow band 0.236 / 0.248 / 0.204, 0.235 / 0.246 / 0.198, 0.238 / 0.247 / 0.219. With anchors the good steps
keep 0.95-1.02 of the amplitude of their usual fit at 0.05-0.9 of the cutoff. The change from one step to the next,
P(O_t - O_t+1) / (P_t + P_t+1) at 0.02-0.06 / 0.06-0.1 / 0.1-0.2 of the cutoff, is around step 16 0.076 / 0.562 / 0.908
in the usual fit and 0.011 / 0.057 / 0.056 with the anchors; between the good steps 1-11, 0.003 / 0.008 / 0.025 and
0.002 / 0.005 / 0.014. There is no truth here: look at the maps of anchor_contrast.png.

With one time weight for every frequency and the SNR rule instead (63c7f5d, the same day) the time term tied the series
more: with anchors the good steps kept 0.90-1.07 of their amplitude, step 16 reached 0.120 and the change around it
0.002 / 0.003 / 0.004, between good steps 0.002 / 0.004 / 0.009. On synthetic series with a truth the weight per
frequency restored the good steps next to bad ones better (object error 0.196-0.199 against 0.209-0.213) and the bad
ones about as well (0.242-0.249 with or without the object's prior, against 0.240-0.243) (docs: lessons).

The anchors seen through the diffraction PSF instead (before 2026-12-08) gave 0.137 / 0.140 / 0.131: the good steps had
1.09-1.53 times the amplitude of their usual fit at 0.05-0.9 of the cutoff, 0.91-1.03 through the gains. On synthetic
bursts with a truth the anchor through the gain gave the better object (Deconvolution.add_anchor).

Step 4: only step 16 is flagged (threshold 0.0399). It takes the anchored restoration (wide band 0.097 -> 0.114, narrow
band 0.204 -> 0.233), and the change around it falls to 0.010 / 0.059 / 0.067. Every other step keeps the usual fit.

Step 5 (2026-12-10, two T4): median SNR 295, threshold 73.9; steps 16 (SNR 4.21) and 47 (23) take the blend of the series.
Wide-band contrast, mean / good steps / step 16 / step 47: 0.126 / 0.129 / 0.122 / 0.122, against 0.126 / 0.129 / 0.113 / 0.123
for the series with anchors; narrow band 0.238 / 0.247 / 0.235 / 0.234 against 0.238 / 0.247 / 0.219 / 0.234. The change from
step 15 to 16 is 0.003 / 0.005 / 0.012 (series 0.012 / 0.048 / 0.042): the blend interpolates its neighbours, so its change is
low by construction, not measured. Every other step keeps the series. (The step-4 run, flag_steps, flagged 16 and 17 this time.)
"""
import copy
import os
import socket
import time

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as pl
import numpy as np
import torch
import yaml
import torchmfbd


def usual_fit(frames, static, patch=128, stride=64, n_iterations=10, sigma=0.015, map=map):
    """Each step on its own: the objects (n_obj, T, m, m) of fits without anchor and without time, and the gain of the
    filter of object 0 in each patch (T, n_patches, patch, patch), the transfer of an anchor made of these objects."""
    P4 = torchmfbd.Patchify4D()
    T, n_obj = frames.shape[:2]

    def fit(t):
        d = torchmfbd.Deconvolution(copy.deepcopy(static))
        torch.manual_seed(0)
        for i in range(n_obj):
            d.add_frames(P4.patchify(torch.tensor(frames[t, i])[None], patch_size=patch, stride_size=stride, flatten_sequences=True),
                         id_object=i, id_diversity=0, diversity=0.0, sigma=sigma)
        d.set_neighbours(P4.neighbours())
        d.deconvolve(infer_object=False, optimizer='lbfgs', simultaneous_sequences=P4.n_patches, n_iterations=n_iterations)
        objs = [np.squeeze(P4.unpatchify(d.obj[i].cpu()[:, None], apodization=6, weight_type='cosine', weight_params=30).numpy()) for i in range(n_obj)]
        return objs, d.object_gain[0].numpy()

    out = list(map(fit, range(T)))
    return np.stack([[o[0][i] for o in out] for i in range(n_obj)]), np.stack([o[1] for o in out])


if __name__ == '__main__':

    npix = 256
    with h5py.File('sequence_8542_npix256_aligned.h5', 'r') as f:
        frames = f['im'][0:49, :, :, 0:npix, 0:npix].astype('float32')       # (T, 2 objects, 12 frames, n, n)
    frames /= np.mean(frames, axis=(-1, -2), keepdims=True)
    T = frames.shape[0]

    with open('spot_8542_anchor.yaml') as f:
        config = yaml.safe_load(f)
    static = copy.deepcopy(config)
    static['optimization']['filter_loss'] = 'wiener'
    static['regularization'].pop('time')

    # One folder per series when the fits are shared among GPUs and machines
    workdir = os.environ.get('WORKDIR')
    shared = (lambda name: torchmfbd.SharedFolderMap(os.path.join(workdir, name))) if workdir else (lambda name: map)

    # 1. The usual fit of every step
    t0 = time.time()
    usual, gains = usual_fit(frames, static, map=shared('usual'))           # (2, T, 244, 244), (T, 9, 128, 128)
    print(f'usual fit of {T} steps: {time.time() - t0:.0f} s')

    # 2. Anchors of the wide band: the flow blend of the nearest good steps, never measured against the step itself;
    # weight 30 frames where the anchor is at least as sharp as the step's own fit (g >= 0.88), else none
    good, contrast = torchmfbd.good_steps(usual[0])
    anchors, info = torchmfbd.blend_anchors(usual[0], good)
    transfers = torchmfbd.blend_transfers(gains, info)                     # the anchors are seen through these filters
    g = torchmfbd.anchor_gate(anchors, usual[0], torchmfbd.cutoff_frequency(config), border=22)
    # no anchor either at a good step whose anchor comes only from steps more than 2 away: the Sun has changed by then
    weights = torchmfbd.drop_far_anchors(torchmfbd.anchor_weights(g), good, info)
    print(f'good steps {good}')
    print(f'anchor weight 30 at {[t for t in range(T) if weights[t] > 0]}, none at {[t for t in range(T) if weights[t] == 0]}')

    # The time term weighted per frequency by how much the Sun changes between consecutive good steps: little at large
    # scales, where it hardly changes, and none where it changes as much as it has power
    change = torchmfbd.change_spectrum(usual[0], good, config)
    print(f'change between good steps: f0 {change["f0"]:.2f} of the cutoff, from {change["pairs"]} pairs')

    # 3. The series with the time term, with the anchors and with every weight 0. Every patch of a window in one batch
    # (9 patches x 5 steps), so that the coupling of the yaml joins all neighbours
    runs = {}
    for name, w in (('anchor', weights), ('time', np.zeros(T))):
        t0 = time.time()
        res = torchmfbd.restore_series([frames[:, 0], frames[:, 1]], config, anchors, w, simultaneous_sequences=45, sigma=0.015,
                                       map=shared(name), transfers=transfers, change_spectrum=change)
        runs[name] = np.stack(res['objects'])                              # (2, T, 244, 244)
        print(f'{name}: {len(set(res["plan"]))} windows, {time.time() - t0:.0f} s')

    # 4. The series as kept: the usual fit where a step departs from the blend of its good neighbours no more than the
    # good steps do (95th percentile), the anchored one where it departs more; the good steps are never flagged. The
    # narrow band follows the flags of the wide band and, where flagged, is mixed per band with the blend of its neighbours
    cut = torchmfbd.cutoff_frequency(config)
    dep = torchmfbd.departure(usual[0], good, cut)
    flags, threshold = torchmfbd.flag_steps(dep, good, keep=good)
    hybrid = np.stack([torchmfbd.hybrid(usual[0], runs['anchor'][0], flags, good),
                       torchmfbd.hybrid(usual[1], runs['anchor'][1], flags, good, cutoff=cut)])
    print(f'flagged {list(np.flatnonzero(flags))} (threshold {threshold:.4f}); the rest keep the usual fit')

    # 5. The series with the blend at the steps of low SNR: a step whose burst has less than a quarter of the median SNR
    # carries little of its own, and its neighbours' blend is the better object; every other step keeps the series
    snr, snr_good, low = torchmfbd.snr_flags(frames[:, 0], config)
    blend = [torchmfbd.blend_anchors(runs['anchor'][i], snr_good)[0] for i in range(2)]
    kept = np.stack([torchmfbd.hybrid(runs['anchor'][i], blend[i], low, snr_good) for i in range(2)])

    out = 'reconstruction_anchor.h5' if not workdir else f'reconstruction_anchor_{socket.gethostname()}_{os.getpid()}.h5'
    with h5py.File(out, 'w') as f:
        for name, obj in (('usual', usual), *runs.items(), ('hybrid', hybrid), ('kept', kept)):
            for i in range(2):
                f.create_dataset(f'{name}_obj_{i}', data=obj[i])
        f.create_dataset('snr', data=snr)
        f.create_dataset('low_snr', data=low)
        f.create_dataset('anchor_0', data=anchors)
        f.create_dataset('anchor_weight', data=weights)
        f.create_dataset('anchor_gate', data=g)
        f.create_dataset('good_steps', data=np.array(good))
        f.create_dataset('plan', data=np.array(res['plan']))
        f.create_dataset('departure', data=dep)
        f.create_dataset('flags', data=flags)

    con = lambda a: a.std(axis=(-1, -2)) / a.mean(axis=(-1, -2))
    worst = int(np.argmin(contrast))
    fig, ax = pl.subplots(2, 4, figsize=(10, 5.625), constrained_layout=True)
    gs = ax[0, 0].get_gridspec()
    for a in ax[0, :]:
        a.remove()
    top = fig.add_subplot(gs[0, :])
    for name, obj, c in (('usual fit', usual, 'C7'), ('time term', runs['time'], 'C0'), ('time term + anchors', runs['anchor'], 'C3')):
        top.plot(con(obj[0]), color=c, label=f'{name}: wide band, mean contrast {con(obj[0]).mean():.3f}')
    top.plot(con(kept[0]), color='k', lw=0.8, label=f'kept: series, blend at low SNR, mean contrast {con(kept[0]).mean():.3f}')
    top.plot(np.flatnonzero(low), con(kept[0])[low], 'ks', mfc='none', ms=6, label=f'low SNR {list(np.flatnonzero(low))}: blend')
    top.plot(con(anchors), 'k:', label='anchor')
    top.set_xlabel('time step'); top.set_ylabel('contrast'); top.legend(fontsize=7)
    lo, hi = np.percentile(runs['anchor'][0, worst], [1, 99])
    for j, (name, img) in enumerate((('usual fit', usual[0, worst]), ('anchor', anchors[worst]), ('time term + anchors', runs['anchor'][0, worst]),
                                     ('kept', kept[0, worst]))):
        ax[1, j].imshow(img / img.mean(), cmap='gray', vmin=lo / runs['anchor'][0, worst].mean(), vmax=hi / runs['anchor'][0, worst].mean())
        ax[1, j].set_title(f'step {worst}, {name}: {con(img):.3f}', fontsize=8)
        ax[1, j].set_xticks([]); ax[1, j].set_yticks([])
    fig.savefig('anchor_contrast.png' if not workdir else f'anchor_contrast_{socket.gethostname()}_{os.getpid()}.png', dpi=150)
