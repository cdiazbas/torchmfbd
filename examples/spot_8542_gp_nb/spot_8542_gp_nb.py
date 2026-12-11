"""The narrow band of the 8542 sequence with a Gaussian-process prior on its object (torchmfbd.series.narrowband_object), after
examples/spot_8542_anchor.

1. Every step's wide band, anchored on the series that spot_8542_anchor keeps (reconstruction_anchor.h5, kept_obj_0), gives the PSFs, and the
   narrow band is restored with them frozen, without prior.
2. The good steps by their wide-band SNR (snr_flags); for every step the prior: the flow blend of the good steps' narrow band (blend_anchors),
   how far a good step's narrow band is from such a blend at that gap (prior_variance, prior_variance_at), and the model error of the frozen
   PSFs counted as noise by the step's SNR (psf_error_by_snr: 10 below a quarter of the median, where the frames carry nothing reliable and
   the prior takes over; 0 above, where they do).
3. Every step again with that prior.

Writes nb_gp.h5 (the narrow band without and with the prior, the blend, the SNR, psf_error) and nb_gp.png.
Needs sequence_8542_npix256_aligned.h5 (as spot_8542_time) and reconstruction_anchor.h5 (run spot_8542_anchor first) in this folder.

On one T4 (2026-12-11): 11 min. psf_error 10 at steps 16 and 47 (SNR 4.21 and 23 against a median of 295). Narrow-band contrast, without /
with the prior: step 16 0.206 / 0.220 (the blend 0.221: the frames of 16 carry nothing reliable, the prior takes over); step 47 0.225 / 0.223;
the other steps within 0.002; mean 0.233 / 0.234. There is no truth here. On CHROMIS 2026-05-09 (Ca II K core, a semi-synthetic hold-out with
a truth) the same prior beat both the blend and the plain fit where the frames are moderately poor (series.narrowband_object).
"""
import copy

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as pl
import numpy as np
import yaml
import torchmfbd
from torchmfbd import series

if __name__ == '__main__':

    npix = 256
    with h5py.File('sequence_8542_npix256_aligned.h5', 'r') as f:
        frames = f['im'][0:49, :, :, 0:npix, 0:npix].astype('float32')     # (T, 2 objects, 12 frames, n, n)
    frames /= np.mean(frames, axis=(-1, -2), keepdims=True)
    T = frames.shape[0]
    with h5py.File('reconstruction_anchor.h5', 'r') as f:
        anchors = f['kept_obj_0'][()]                                         # (T, 244, 244), the wide band kept by spot_8542_anchor

    with open('spot_8542_gp_nb.yaml') as f:
        config = yaml.safe_load(f)
    config['regularization'].pop('time', None)
    config['optimization']['filter_loss'] = 'wiener'
    config['optimization']['half_spectrum'] = False

    def nb(t, **prior):
        return series.narrowband_object(frames[t, 0], frames[t, 1], copy.deepcopy(config), anchor=anchors[t], **prior)['object']

    # 1. Without prior
    plain = np.stack([nb(t) for t in range(T)])

    # 2. The prior of every step
    snr, good, low = series.snr_flags(frames[:, 0], config)
    r = series.psf_error_by_snr(snr)
    cfg_patch = copy.deepcopy(config); cfg_patch['object1'] = copy.deepcopy(config['object2'])
    # gaps up to 4: the low-SNR steps of this series have good neighbours 2 apart, and prior_variance's cost grows as the
    # number of good steps times max_gap squared (one flow blend per pair)
    pv = series.prior_variance(plain, good, cfg_patch, max_gap=4)
    blend, info = series.blend_anchors(plain, good)

    # 3. With the prior
    gp = []
    for t in range(T):
        gap = max(1, abs(int(info['src_a'][t]) - int(info['src_b'][t])))
        C, _ = series.prior_variance_at(pv, gap)
        gp.append(nb(t, prior_mean=blend[t], prior_variance=C, psf_error=r[t]))
    gp = np.stack(gp)

    with h5py.File('nb_gp.h5', 'w') as f:
        f.create_dataset('nb_plain', data=plain)
        f.create_dataset('nb_gp', data=gp)
        f.create_dataset('nb_blend', data=blend)
        f.create_dataset('snr', data=snr)
        f.create_dataset('psf_error', data=r)

    con = lambda a: a[..., 22:-22, 22:-22].std(axis=(-1, -2)) / a[..., 22:-22, 22:-22].mean(axis=(-1, -2))
    fig, ax = pl.subplots(2, 4, figsize=(10, 5.625), constrained_layout=True)
    gs = ax[0, 0].get_gridspec()
    for a in ax[0, :]:
        a.remove()
    top = fig.add_subplot(gs[0, :])
    top.plot(con(plain), color='C7', label=f'no prior: mean contrast {con(plain).mean():.3f}')
    top.plot(con(gp), color='C3', label=f'with the prior: mean contrast {con(gp).mean():.3f}')
    top.plot(np.flatnonzero(r > 0), con(gp)[r > 0], 'ks', mfc='none', ms=6, label=f'psf_error 10: {list(np.flatnonzero(r > 0))}')
    top.set_xlabel('time step'); top.set_ylabel('narrow-band contrast'); top.legend(fontsize=7)
    worst = int(np.argmin(snr))
    lo, hi = np.percentile(gp[worst] / gp[worst].mean(), [1, 99])
    for j, (name, img) in enumerate((('no prior', plain[worst]), ('blend', blend[worst]), ('with the prior', gp[worst]), ('no prior, a good step', plain[good[0]]))):
        ax[1, j].imshow(img / img.mean(), cmap='gray', vmin=lo, vmax=hi)
        ax[1, j].set_title(f'{name}: {con(img):.3f}', fontsize=8)
        ax[1, j].set_xticks([]); ax[1, j].set_yticks([])
    fig.savefig('nb_gp.png', dpi=150)
