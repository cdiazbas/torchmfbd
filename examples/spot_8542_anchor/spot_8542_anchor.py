"""The 8542 sequence of spot_8542_time restored with anchors (torchmfbd.series).

Bad steps of a series are restored from their own frames, held by an anchor: an image of the object at the time of the
burst, the flow blend of the nearest good steps, which enters the fit as one more frame seen through the diffraction PSF.
The wide-band and narrow-band objects are fitted together, so the narrow band gets the PSFs the anchor selected.

1. Every step on its own, without anchor and without time (the usual fit): the source of the anchors.
2. The good steps (usual contrast above the median), one anchor per step blended from them, its gate and weight.
3. The series in windows of 5 steps with the time term and the anchors (restore_series), and, for comparison, the same
   with every anchor weight 0 (the time term alone).

Writes reconstruction_anchor.h5 (objects of both runs and the usual fit, anchors, weights) and anchor_contrast.png.
Needs sequence_8542_npix256_aligned.h5 in this folder, as spot_8542_time.

Several GPUs, on one or several machines: with WORKDIR set to a folder every machine sees, the windows of both series
are shared through torchmfbd.SharedFolderMap. Start the script once per GPU, on any machine,

    WORKDIR=/shared/anchor_8542 CUDA_VISIBLE_DEVICES=2 python spot_8542_anchor.py
    WORKDIR=/shared/anchor_8542 CUDA_VISIBLE_DEVICES=3 python spot_8542_anchor.py

each process takes the windows nobody has taken and every one writes the same result (to a name of its own, so they do
not overwrite each other's file). The usual fit, which the anchors need, is shared in the same way, one step per fit.
Starting the script again resumes: what is in WORKDIR is not computed again. All GPUs of one type: the same window
differs by a few per cent between a T4 and a V100S.

On a T4 (2026-12-06): the usual fit of the 49 steps 185 s, each series 16 windows in 380 s. 24 good steps; anchor weight 30
on all but steps 13 and 19. Mean wide-band contrast 0.124 (usual fit), 0.121 (time term), 0.137 (time term + anchors);
the very bad step 16 0.097, 0.113 and 0.131; narrow band 0.236, 0.233 and 0.244. There is no truth here: a higher
contrast does not tell sharpness from amplified noise, look at the maps of anchor_contrast.png.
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
    """Each step on its own: the objects (n_obj, T, m, m) of fits without anchor and without time."""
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
        return [np.squeeze(P4.unpatchify(d.obj[i].cpu()[:, None], apodization=6, weight_type='cosine', weight_params=30).numpy()) for i in range(n_obj)]

    out = list(map(fit, range(T)))
    return np.stack([[o[i] for o in out] for i in range(n_obj)])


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
    usual = usual_fit(frames, static, map=shared('usual'))                  # (2, T, 244, 244)
    print(f'usual fit of {T} steps: {time.time() - t0:.0f} s')

    # 2. Anchors of the wide band: the flow blend of the nearest good steps, never measured against the step itself;
    # weight 30 frames where the anchor is at least as sharp as the step's own fit (g >= 0.88), else none
    good, contrast = torchmfbd.good_steps(usual[0])
    anchors, info = torchmfbd.blend_anchors(usual[0], good)
    g = torchmfbd.anchor_gate(anchors, usual[0], torchmfbd.cutoff_frequency(config), border=22)
    weights = torchmfbd.anchor_weights(g)
    print(f'good steps {good}')
    print(f'anchor weight 30 at {[t for t in range(T) if weights[t] > 0]}, none at {[t for t in range(T) if weights[t] == 0]}')

    # 3. The series with the time term, with the anchors and with every weight 0. Every patch of a window in one batch
    # (9 patches x 5 steps), so that the coupling of the yaml joins all neighbours
    runs = {}
    for name, w in (('anchor', weights), ('time', np.zeros(T))):
        t0 = time.time()
        res = torchmfbd.restore_series([frames[:, 0], frames[:, 1]], config, anchors, w, simultaneous_sequences=45, sigma=0.015,
                                       map=shared(name))
        runs[name] = np.stack(res['objects'])                              # (2, T, 244, 244)
        print(f'{name}: {len(set(res["plan"]))} windows, {time.time() - t0:.0f} s')

    out = 'reconstruction_anchor.h5' if not workdir else f'reconstruction_anchor_{socket.gethostname()}_{os.getpid()}.h5'
    with h5py.File(out, 'w') as f:
        for name, obj in (('usual', usual), *runs.items()):
            for i in range(2):
                f.create_dataset(f'{name}_obj_{i}', data=obj[i])
        f.create_dataset('anchor_0', data=anchors)
        f.create_dataset('anchor_weight', data=weights)
        f.create_dataset('anchor_gate', data=g)
        f.create_dataset('good_steps', data=np.array(good))
        f.create_dataset('plan', data=np.array(res['plan']))

    con = lambda a: a.std(axis=(-1, -2)) / a.mean(axis=(-1, -2))
    worst = int(np.argmin(contrast))
    fig, ax = pl.subplots(2, 4, figsize=(10, 5.625), constrained_layout=True)
    gs = ax[0, 0].get_gridspec()
    for a in ax[0, :]:
        a.remove()
    top = fig.add_subplot(gs[0, :])
    for name, obj, c in (('usual fit', usual, 'C7'), ('time term', runs['time'], 'C0'), ('time term + anchors', runs['anchor'], 'C3')):
        top.plot(con(obj[0]), color=c, label=f'{name}: wide band, mean contrast {con(obj[0]).mean():.3f}')
    top.plot(con(anchors), 'k:', label='anchor')
    top.set_xlabel('time step'); top.set_ylabel('contrast'); top.legend(fontsize=7)
    lo, hi = np.percentile(runs['anchor'][0, worst], [1, 99])
    for j, (name, img) in enumerate((('usual fit', usual[0, worst]), ('anchor', anchors[worst]), ('time term', runs['time'][0, worst]),
                                     ('time term + anchors', runs['anchor'][0, worst]))):
        ax[1, j].imshow(img / img.mean(), cmap='gray', vmin=lo / runs['anchor'][0, worst].mean(), vmax=hi / runs['anchor'][0, worst].mean())
        ax[1, j].set_title(f'step {worst}, {name}: {con(img):.3f}', fontsize=8)
        ax[1, j].set_xticks([]); ax[1, j].set_yticks([])
    fig.savefig('anchor_contrast.png' if not workdir else f'anchor_contrast_{socket.gethostname()}_{os.getpid()}.png', dpi=150)
