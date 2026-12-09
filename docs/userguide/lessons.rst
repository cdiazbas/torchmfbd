.. include:: ../code_name
.. _lessons:


Choosing the settings: what was measured
========================================

This page collects what was learnt while testing |torchmfbd| against scenes with a known truth: synthetic bursts
(an object with a :math:`k^{-3}` power spectrum, Kolmogorov seeing, image motion and noise) and crops of the
CRISP 8542 sunspot of ``examples/spot_8542`` degraded with known seeing. Every number comes with the conditions it
was measured under; outside them it may not hold. The scenes and the metrics are in ``benchmarks/``, so any of these
results can be measured again, or measured for a new setting, with one command.

Errors are quoted as the rms of the difference between the object and the truth (seen through the diffraction limit),
divided by the standard deviation of the truth; a relative change of the error is quoted in percent. Unless stated
otherwise: LBFGS, 10 iterations, 12 frames.


Patch size and stride
---------------------

* **Use 128-pixel patches with a stride of 32 and an apodization border of 24 pixels**, as ``examples/spot_8542``
  now does. Against 64-pixel patches (stride 32, border 10), with the marginal loss: object error 13 to 23 % lower
  and PSF transfer error 29 to 45 % lower, in four sets of 31 scenes each (synthetic and real crops: standard,
  6 frames, twice the noise, and seeing that changes across the field). With the joint loss on a 512-pixel burst the
  run takes about three times longer (8 → 24 s on a V100S GPU).
* With 64-pixel patches the patch edges bias the fit: iterating longer makes the object worse (2 scenes, D/r0 5,
  joint loss: error 0.098 after 10 iterations, 0.139 after 30). With 96 to 128 pixels it does not.
* When the seeing changes across the field (anisoplanatism, a layer at 5 km), a stride of 64 is unsafe: with
  128-pixel patches the mean barely improves (−0.3 %) and 3 of 12 scenes come out more than 25 % worse (marginal
  loss). A stride of 32 holds.
* Larger patches do not help further: with a turbulent layer at 15 km, 160 and 192 pixels give −18.9 % and −15.8 %
  against −20.7 % for 128 pixels (joint loss, fixed prior).


The example as it ships: joint loss, ``s_u_joint: auto`` and patch coupling
---------------------------------------------------------------------------

``examples/spot_8542`` uses the joint loss with the object prior level taken from the noise (``s_u_joint: auto``) and
the ``coupling`` regularization (``lambda`` 30, ``n_modes`` 10), which pulls together the low-order wavefront
coefficients of neighbouring patches. Against the marginal loss it used before (128-pixel patches, stride 32,
LBFGS 10; each number is the mean of the per-scene changes):

* 42 scenes with neighbouring patches (real sunspot crops and two-layer seeing), the example as shipped: object
  error 11.1 % lower, 33 better (sign test p = 0.0003), none more than 25 % worse; with seeing that changes across
  the field, real crops −20.0 %;
* 55 scenes with 6 frames: −10.6 %, 43 better, none more than 25 % worse;
* 13 synthetic one-patch scenes: −20.3 % (13 of 13).

The last two were measured with the same three settings given on the command line of ``benchmarks/run.py``, before
the example's configuration was changed.

Confirmed on hold-out scenes, which were not used to choose the configuration (every seed changed; 128-pixel
patches, stride 32, Tesla V100S): −15.4 % on 42 scenes with neighbours (35 better, none more than 25 % worse), −11.9 %
on 55 scenes with 6 frames (38 better) and −24.8 % on 13 synthetic scenes (13 better). Two starts of the configuration
differ by 1.0 to 2.1 % per scene on these sets. On a Tesla T4 (another GPU type) the hold-out gain on the 42 scenes
is −12.9 % (35 better; one real scene more than 25 % worse).

All three parts are needed:

* The coupling with the marginal loss gives nothing measurable (−1.4 %, inside its ±8 % spread).
* The joint loss with the coupling but a fixed prior level fails on 6-frame bursts (6 real scenes more than 25 %
  worse); ``s_u_joint: auto`` prevents it.
* The coupling needs all patches of an image in one batch (``simultaneous_sequences`` at least the number of
  patches) and the pairs of neighbours (``set_neighbours(patchify.neighbours())``), as the example scripts do.
* The coupling does not rescue a stride of 64: with the marginal loss it is 23.5 % worse than a stride of 32, and a
  coupling of 100 does not change that.


Object filter: ``scharmer`` or ``garrote``
------------------------------------------

Measured with the joint loss only. The ``scharmer`` of these measurements is today's ``scharmer_binary``: until
November 2026 ``scharmer`` was the binary mask; it now names the filter as MOMFBD applies it (see the configuration).

* ``scharmer`` is MOMFBD's filter so that a restoration can reproduce MOMFBD's; it is not the most accurate. On the
  bench (55 scenes, ``kl.yaml``, V100S) it is 3.8 % worse than ``scharmer_binary`` (better in 13 of 55; ``real`` +8.2 %,
  0 of 18; ``synth`` -0.1 %), and ``garrote`` 2.6 % worse: the continuous gain attenuates real signal at 0.25-0.50 of
  the cutoff. The fit is the same with either filter. Where the PSFs are poor (a step of bad seeing fitted from 15
  frames), it removes the stripes the binary mask leaves: the Ca K power at 0.5-1.0 of the cutoff fell from 3365 to 783
  times MOMFBD's on a CHROMIS step.

* With 64-pixel patches, ``garrote`` lowers the object error by 8.0 % (29 of 31 scenes), mostly above half the
  diffraction cutoff, and leaves the PSFs unchanged.
* With 128-pixel patches (stride 64) ``scharmer`` (Löfdahl–Scharmer) is better: −23.0 % against −20.8 % for
  ``garrote``, both relative to 64-pixel patches with ``scharmer``. It is also better when the true PSFs are given
  (0.121 against 0.124), so the difference is the filter, not the fit. The default stays ``scharmer``.
* With 6 frames and 64-pixel patches ``garrote`` makes no difference (−0.7 %).
* On top of the example's coupling (128-pixel patches) ``garrote`` is slightly worse (+1.5 %).
* ``garrote`` changes the object smoothly when the data change slightly; the ``scharmer`` mask switches frequencies
  on or off, and a change of one part in :math:`10^4` in the frames can make the object jump.


What cannot be recovered
------------------------

* Between half and three quarters of the diffraction cutoff nothing is recovered: the error there is as large as the
  truth's own signal (0.99 to 1.00 of it), even when the true PSFs are given. With 64-pixel patches the code makes it
  worse by adding false power: the error in that band is three times the truth's signal, against once for 128-pixel
  patches (6 real scenes, D/r0 10, joint loss).


The marginal loss: when to stop fitting the object spectrum
------------------------------------------------------------

The example now uses the joint loss; this applies when the marginal loss is chosen.

* ``stop_psd_optimization`` freezes the parameters of the object power spectrum after that many modes have been
  added. Freezing early gives PSFs that are too narrow; fitting to the end (as the code did before it honoured the
  option) gives PSFs that are too broad.
* With 128-pixel patches (stride 32, border 24), any early stop beats fitting to the end.
  At the shipped value of 20 the object error drops from 0.315 to 0.251 and the PSF transfer error from 0.274 to
  0.226 (12 of 13 synthetic scenes better); with the seeing changing across the field, 0.338 → 0.263 (12 of 12).
  Stopping at 5 or 14 gives about the same (0.230 and 0.233 on the synthetic set): the differences between the three
  are within the run-to-run spread of these sets (±8.6 %), so there is no reason to move from 20.
* With 64-pixel patches the result was the same: stopping at 20 was better than fitting to the end in 11 of 13
  synthetic scenes (object error 0.455 → 0.304, PSF error 0.465 → 0.439).


The joint loss: level of the object prior
-----------------------------------------

* With 96- and 128-pixel patches the best ``s_u_joint`` grows linearly with the noise and with the inverse of the
  number of frames: about :math:`250\,(\sigma/0.02)\,(12/N)` for frames divided by their mean (measured at 96
  pixels, checked at 128). ``s_u_joint: auto`` applies this rule.
* With 64-pixel patches do not apply that rule: it makes the object worse than the fixed ``s_u_joint = 250``
  (+6.5 % in standard conditions, +9.2 % with 6 frames, +57 % with twice the noise; 31 scenes).


The optimizer
-------------

* LBFGS amplifies tiny changes: a change of one part in :math:`10^7` in the frames changes the object by 32 to 35 %
  (Adam: by :math:`10^{-6}`). The same configuration run on another machine gives a different result: the PSF error
  of one scene differed by up to 0.24 between a Mac and a Linux CPU, and by 3 to 4 % between two GPU types (V100S and
  T4). **Compare configurations only on the same machine**, and over many scenes. Two starts of the same
  configuration differ by about ±8 % per scene with the marginal loss and ±2.5 % with the joint loss: a difference
  smaller than that, scene by scene, is not a result.


Time series (``filter_loss: wiener_time``)
------------------------------------------

* Each time step is weighted by its own noise. A step ten times noisier than the rest no longer spoils the PSFs of
  the whole series (error of the quiet steps 1.17 → 0.46, against 0.45 with no noisy step); with twice the noise the
  effect is small (0.50 → 0.47) and with 1.3 times it is none.
* ``regularization.time.mask_window`` (default 3) computes the ``scharmer`` mask, or the ``garrote`` gain, of each
  step from the step and its neighbours. With 1, a badly degraded step keeps an error of 0.72; with 3 it comes back to
  the error of a clean step (0.19).
* With seeing that changes across the field and an evolving scene (6 synthetic scenes of 4 steps, 128-pixel
  patches, the example's joint loss), the time term is the large gain: −31.8 % at a weight of 1.5e-4 (6 of 6). The
  coupling adds about 4 % on top at that weight (−3.9 %, 5 of 6, with the second layer at 5 km; −3.8 %, 6 of 6, at
  15 km), and nothing without the time term or with a weight of 5e-4, which is itself 1.5 % worse than 1.5e-4. The
  coupling acts within each time step, never across steps.
* With the best weight of the time term the first and last steps improve less than the middle ones, because they have
  one neighbour. Penalizing the curvature of the time evolution instead of the difference between steps does not
  change this (mean error 0.224 → 0.219) and makes a series with one bad step worse (0.202 → 0.214).
* With ``remove_gradient_apodization`` the time term of the restored object links the whole objects, plane included
  (6 synthetic scenes of 12 steps with 2-px motion between steps, 3 of them with bad steps; T4): the plane of the
  object comes 11-25 % closer to the truth's (6 of 6) and the object error falls by 0.03-0.29 % (6 of 6). Linking the
  planes in the loss of the fit as well was worse: the fit traded tip-tilt for the difference between neighbouring
  planes, and on one scene with a bad step the object was 2.7-17 % worse over three iteration settings.

The real Sun in time
^^^^^^^^^^^^^^^^^^^^

The synthetic evolution above is a mix of two random fields. The ``real-time`` set of ``benchmarks/`` follows the real
solar evolution of the SST/CRISP 8542 sequence of ``examples/spot_8542_time``: the sharpest frame of each step is the
truth, and 3 windows of 4 steps are degraded with two-layer seeing at D/r0 5 and 10 (6 scenes, 12 frames, noise 0.02).
The truth keeps the sequence's own noise (σ/μ ≈ 0.015), about 0.09 of its contrast inside the cutoff, which no
configuration can go below.

* **The weight of the time term.** The weight that suits the synthetic scenes (1.5e-4) is too weak for the real Sun:
  on hold-out scenes at D/r0 10 it is worse than no time term (0.396 against 0.367), and 5e-4 is better than both
  (0.348; mean −5.8 % against 1.5e-4). At D/r0 5 both weights bring 0.336 to 0.202. Between 5e-4 and 1.5e-3 the result
  is flat; on the synthetic set 5e-4 costs +5.3 % on the default scenes and nothing on the hold-out ones. Without the
  time term at D/r0 10 the object is sharp but false; with too weak a weight it stays almost as blurred as a frame.
* **Bad steps already borrow from good ones.** With the seeing alternating between D/r0 5 and 10 from step to step,
  the time term brings the bad steps from 0.37 to 0.24, next to the good ones (0.22). Equalising the power spectrum
  of each step towards the sharpest one after the fit adds nothing (+0.2 %).
* **How the Sun changes between steps.** Over one step the fraction of the power that changes grows from 1.5 % at the
  largest scales to 100 % at 0.6 of the cutoff. Yet taking time weight away where the Sun renews is worse (+1.6 to
  +6.6 %): at those frequencies the term averages the noise of neighbouring steps, which is worth more than the
  evolution it blurs. Giving them more weight is not robust either (−2.0 %, then −0.4 % on hold-out scenes).
* **Solar motion.** The Sun moves 0.3 px per step (median); removing the motion perfectly would improve the object by
  2 to 6 %. A second fit on frames aligned with the flow of the first fit's objects gains about 2 % (−2.8 and −3.8 %
  on hold-out scenes, 6 of 6, but +0.4 % on the default ones of one GPU) at twice the time; the flow of the mean
  frames is worse (+3.5 %).
* **Speed.** In a time-series fit the loss computed the ``scharmer`` mask (a flood fill on the CPU) at every
  evaluation and did not use it, and solved the time term patch by patch in a Python loop. Without both, one window of
  7 steps of the real sequence (25 patches, 2 objects, LBFGS 10) takes 31 s instead of 215 s on a V100S, with the same
  objects bit for bit, and ``examples/spot_8542_time`` takes 6 min 50 s for its 49 steps instead of 41 min. Fewer
  iterations do not pay: 8 instead of 10 save 20 % of the time and cost 7 % of object error.
* **Patches every 64 pixels in the time path** (the time example since 2026-11-23): 2.4 times faster than every 32 on
  6 synthetic 15-step series with a known truth (mean object error +0.45 %, worst +2.1 %, coupling kept at 30; with
  100, +1.4 to +4.2 %), and 2.6 to 2.9 times faster with no visible difference on real CHROMIS wide-band and Ca II K
  data. Measured on the same series and not worth it: the time solve in complex64 (6 % faster, up to +1.3 %), windows
  every 5 steps instead of 3 (1.6 times faster, −5.6 to +4.0 %), fewer LBFGS evaluations (inner 10 or 5, outer 5: +7 to
  +78 %), 30 outer iterations (much worse: overfitting), and starting a window from the modes its steps had in the
  previous one (no gain at 10 iterations; at 5 it loses as much as a cold start). The 128 cores of a 2 × EPYC 7742 give about a third
  of a V100S: the fit is bound by memory bandwidth (elementwise products and dtype copies, not the FFTs).
* **Not useful here:** a window of 8 steps instead of two of 4 (+2.7 %), stride 16 (−0.3 % at 3 times the time),
  more iterations (+19 %), 96-pixel patches (+16 %), no coupling (+5 %) or coupling 100 (+3 %), ``mask_window`` 1 or
  5 (±2 %), and a mean high-order halo in the OTF (+4.7 %, even with the true D/r0). ``s_u_joint`` has no effect
  with ``wiener_time``.
* ``wiener_time_contrast`` weighted the time term by a contrast divided by the mean of apodized patches, which is
  near zero: +63 % on these scenes before the fix. Even computed right it only weakens the time term on the better
  steps, which is worse at D/r0 10.

Very bad steps and long series
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Measured on 49-step series whose truth is the restored real sequence, with two-layer seeing that changes from step to
step (realistic and harsh random walks of D/r0, central blocks of 5 to 47 bad steps at D/r0 20, noise 0.01 to 0.06),
the library's configuration and LBFGS 10 (November 2026).

* **Why a very bad step is lost.** With one time weight for every link, the PSF fit of a step whose frames are far
  below the noise invents a PSF far too sharp: the power of its estimated OTFs is 27 to 73 times the true one, against
  1.6 to 5 for a good step. The object of such a step comes out smooth, and the uniform weight cannot help: strong
  enough to anchor the bad step, it blurs the good ones.
* **The SNR rule** (``regularization.time.snr_threshold``, on by default) weights each link by ``12 / SNR`` of its
  weaker step, at least 1 and at most 100, and only when a better step is within the window
  (``snr_reference: window``). The SNR is measured on the step's own frames (``torchmfbd.step_snr``). 12 is a
  constant. It was read as 1/f, with f ≈ 0.08 the fraction of power the Sun changes per step in the CRISP 8542 sequence,
  but on synthetic bursts with f from 0.024 to 0.16 thresholds 6 to 48 did alike with no trend in f; what matters is
  that the rule is on (with one step at D/r0 20, switching it off doubled that step's error in one series). The power ratio of the bad steps' OTFs then falls to 1 to 2. Against the example as it was: better in 12
  of 12 new series (mean −23.7 %); on the real sequence the very bad step 16 goes from a contrast of 0.065 to 0.087.
  Between thresholds 6 and 48 the error changes by −3.6 to +6.4 %, and the weight from ×0.25 to ×4 by 3 to 8 %, except
  too little weight with 6 frames (+25 %).
* **Windows that do not depend on the length of the series.** Windows that start at the first step (7 every 4)
  changed the same step by up to 31 % between a series of 49 steps and the same steps cut to 15.
  ``torchmfbd.plan_time_windows`` places windows of 5 steps every 3 on the absolute step index, and each step is taken
  from its own window: with the same window on the same GPU type a step comes out the same bit for bit, whatever the
  length of the series. A step below the noise (SNR < 1) gets a window that reaches the nearest step with SNR ≥ 12,
  at most 6 steps away (1/(2f)). Windows every step cost 2.3 times as many fits for 0.7 % less error. Only the two
  steps at each end of a cut, and a bad step whose good neighbour is cut away, change: that is information the shorter
  series does not have.
* **Not useful:** chaining the windows (a two-filter smoother, or one pass of linear messages: it reproduces the
  whole-series fit, and the whole series ties long blocks of bad steps to the good ones), a fixed threshold when every
  step is noisy (+7.5 % at noise 0.04; the window reference fixes it), the exponent 0.5 of the rule (too weak next to a
  good step), a Kolmogorov prior per step and a prior on the wavefront variance (−1 to −3 %, nothing once the rule is
  on), several windows in one call (no faster, +5 to +15 %: the line search of LBFGS is shared), and 5, 10 or 40
  inner LBFGS iterations instead of 20 (+24 to +79 %, and +9 to +26 %).
* **The middle of a long bad block** has no information to recover (about 0.55 at the centre of a 47-step block with
  any method), and a series made only of bad steps has no step to lean on.
* **Reproducibility across GPUs.** The same window fitted on a T4 and on a V100S differs by up to 9 % in a single step;
  compare methods on the same GPU type and on means over many series, never on single steps.
* **Warping along the measured motion does not help yet.** Measuring the flow of each step against the window's mean
  geometry (``torchmfbd.destretch``), warping the frames, fitting and warping back lowers the error of a texture that only
  moves (−22 % at 1 px per step, −28 % at 2.24), but with the real solar evolution it is worse in 4 of 6 series (mean
  +0.7 %; +1.4 % with a constant velocity per window) and the real sequence flickers more (0.107 to 0.121), at 3 to 6
  times the time. Restored objects that evolve read as 0.2 to 0.5 px of motion per window, as much as a texture moving
  1 px per step, so the measured flow cannot tell evolution from motion. Compensating only the windows that read more
  than 0.6 px kept −21 % at 2.24 and 3 px per step on new sets and left 6 new slow series as they were (mean +0.1 %).
* **Repairing a series restored without time term** (``torchmfbd.repair_series``), when only the restored objects are
  left: only the steps with less than half the median power are replaced. By default (``method='interpolate'``) a weak
  step becomes the linear interpolation in time of its nearest good neighbours. With ``method='deconvolve'`` the objects
  are deconvolved again with the time path, one frame per step, with the SNR rule fed by each step's power relative to
  the median step (``snr_source: power``), and blurred back with the patch's mean OTF over the series. On 12 synthetic
  series with a truth the deconvolution lowered the error in 11 (−3 to −15 %) and raised it by 1.6 % in one; replacing
  every step raised it by 12.5 % in one series. On real CHROMIS products at 11.9 s cadence, with the damage of real bad
  steps put on good ones, the interpolation was closer to the truth than such a deconvolution at any time weight in all
  8 cases of runs of 1 or 3 bad steps (by 5 to 52 %); the deconvolution won only on runs of 5 blurred steps with a
  weight 100 times lower, which on the real bad run let its mosaic edges through. Replacing every step of the real
  series smoothed the Sun in time (contrast of the good steps 0.148 to 0.140) and jumped at the window seams. The full
  method from the raw frames does about twice as well as either. On the real CRISP sequence the very bad step 16 comes
  within 0.115 of the full method (0.548 before) with the deconvolution, in 38 s.

* **Anchors for the bad steps of a real series** (``torchmfbd.series``, ``Deconvolution.add_anchor``). A burst taken
  in bad seeing does not fix the amplitude of its PSFs: a soft object through mild PSFs explains the frames as well as
  a sharp one through strong PSFs. Each step gets an anchor, the flow blend of the nearest good steps (usual contrast
  above the median) moved to its time, which enters the fit as one more frame (through the diffraction PSF then; see
  below) with
  the weight of 30 frames, only where it is at least as sharp as the step's own restoration (g >= 0.88). On the
  CHROMIS 2026-05-09 wide band (25 tiles of 512 px, 50 steps, 55 of 165 frames, with the time term) the bad steps went
  from contrast 0.194 to 0.219 over the field and the good ones from 0.225 to 0.231; on a sunspot tile the worst step
  from 0.137 (usual fit) and 0.195 (time term alone) to 0.203. The flow must come from the good steps: the anchor of
  one good step warped onto the bad step's own soft restoration (10 px rms of flow) tore the granulation and was worse
  than no anchor. ``examples/spot_8542_anchor`` runs the whole chain.

* **An anchor made of restorations is seen through their filter, not through the diffraction PSF**
  (``Deconvolution.object_gain``, ``add_anchor(transfer=...)``, ``series.blend_transfers``). A usual restoration is the
  object times the gain of its filter, with the diffraction already removed. Modelled as the object through the
  diffraction OTF, the anchor pulls the fit towards anchor / S_d, sharper than the anchor, and towards PSFs too strong.
  On synthetic bursts of one Sun in good and in bad seeing, the bad burst anchored on the usual restoration of the good
  one came closer to the truth through the gain than through S_d in 6 of 6 cases (object error 0.0917 against 0.0997
  for one of them), its fitted MTF at 2-7 cycles 0.91-1.00 of the true one against 0.85-0.97 (1.24-2.39 without the
  anchor). On the 8542 example the good steps of the anchored series had 1.09-1.61 times the amplitude of their usual
  fit at 0.05-0.7 of the cutoff through S_d, 0.93-0.98 through the gain; the bad step 16 kept most of its gain and the
  same flicker with its neighbours (2026-12-08).

* **Keep the anchored restoration only where a step needs it** (``series.departure``, ``flag_steps``, ``hybrid``). At
  the bad steps every channel keeps a fraction of the large-scale power of its neighbours (wide band and K core 0.27
  and 0.21 of the blend, against 1.01 and 0.99 at good steps), so a step is flagged when it departs from the blend of
  its good neighbours at 0.02-0.06 of the cutoff more than 95 % of the good steps do; the others keep the usual fit,
  unchanged. On the CHROMIS 2026-05-09 series, with the threshold of a sunspot tile (0.0454, 10 of its 11 bad steps
  flagged), the wide band of three other tiles (plage, umbra, quiet Sun) flagged every bad step of 43-46 and no good
  one, and in plage and quiet Sun their contrast rose from 0.046-0.066 to 0.080-0.094. A good step can still pass
  the threshold (by construction 5 % of them): on the sunspot tile the sharpest step was flagged and softened (0.242
  to 0.230), so the steps a seeing proxy calls good are kept as they are (``flag_steps(..., keep=good)``).
  The narrow band is flagged by the wide band's step: flagged tuning by tuning, a step whose seeing changed during its
  scan kept its best tunings unflagged (32-34 of 44 bad tunings flagged) and a dip in contrast; by the wide band's
  step all 44 were flagged and none of the 55 good ones, on each of the three tiles. At a flagged step the
  narrow band is restored with the PSFs of the anchored wide band and mixed per band with the blend of its neighbours
  (``band_mix``). On the sunspot tile, without the mix the bad steps flickered from one step to the next (0.64 at 0.02-0.06 of the cutoff,
  good steps up to 0.31), with it they did not (0.008); the K core of steps 43-46 went from 0.237-0.277 to
  0.300-0.315, next to 0.343 at step 40.
  ``series.narrowband_object`` makes that narrow band, burst by burst (one tuning's frames), and
  ``series.NoiseWhitening`` whitens its noise first: the CHROMIS narrow-band noise is low-passed, with 1.9-2.1 times
  more power in band than beyond the cutoff, where the fit takes its noise level from; unwhitened, the joint fit of the
  bad step 44 passed 20200 times the usual fit's power at 0.4-0.7 of the cutoff, whitened 495 times.

* **Weight the time term by how much the Sun changes, frequency by frequency** (``torchmfbd.change_spectrum``,
  ``restore_series(change_spectrum=...)``). The time term is a Gaussian prior on the change between consecutive steps,
  and its right weight is s2 / P_delta(f), with P_delta the power of that change: large at large scales, where the Sun
  hardly changes, small where it changes as much as it has power. One weight for every frequency is far from it: on the
  8542 example the configured one was 50-80 times what the change of its good steps calls for at 0.05-0.3 of the
  cutoff and about right at 0.7, so the restored steps changed 3-6 times less than the usual fits and the good steps
  lost 6-10 % of their amplitude there, far from bad steps as much as next to them. With the weight measured from the
  usual fits of consecutive good steps (P_delta = 2 min((f / f0)^2, 1) P_O, f0 0.85 of the cutoff on that series) the
  good steps kept 0.98-1.04 of their amplitude; on synthetic 16-step series with a truth the good steps next to bad
  ones went from an object error of 0.213 / 0.209 to 0.196 / 0.199 and the bad steps stayed (0.240 / 0.243 against
  0.242 / 0.243) (2026-12-08). Leaning the time term one way instead (a step leans on its neighbours in proportion to
  their SNR over its own) hardly changed the 8542 example (good steps at 0.92-0.98 of their amplitude either way): the
  pull on the good steps did not depend on whether they had bad neighbours.

* **With that weight, give the time path the object's prior** (``regularization.time.object_prior``). A good step
  without anchor is then free to change, and the time loss, which has no prior on the object, fits it with PSFs that
  over-sharpen it: on CHROMIS 2026-05-09 tiles 4_1 and 1_2 the good steps 40 and 49 (no anchor: the gate drops it) rose
  to 0.173 / 0.133 and 0.512 / 0.464 in contrast against 0.154 / 0.116 and 0.493 / 0.446 of their own usual fits; with
  the prior 0.155 / 0.117 and 0.494 / 0.447, the bad steps 43-46 unchanged within 0.002 (0.075-0.092 and 0.381-0.411,
  as high as the hybrid of the night-15 rule, 0.081-0.094 and 0.367-0.401). On the synthetic series it made the bad
  steps slightly worse (0.242 -> 0.248): off by default.

* **No anchor for a good step whose anchor comes from far away** (``series.drop_far_anchors``). At the end of a run of
  good steps the blend comes from a step several steps back, and the Sun has changed by then: step 46 of the 8542
  example, good between bad steps and anchored on step 41 alone, came out at 0.124 in contrast against 0.110 of its
  usual fit; without that anchor 0.114, and nothing else changed (2026-12-08).

* **Good steps are not all equal.** On CHROMIS 4_1 and 1_2 the best-seeing step (40, seeing proxy 28155 against 7893
  and 6263 at its good neighbours) has 1.12 times the amplitude of the blend of its neighbours at 0.02-0.06 of the
  cutoff and 1.2-1.6 times at 0.06-0.5; its neighbours 1.01-1.38. It departs from that blend in the raw frames as in
  the restorations, so the neighbours are the incomplete ones. A prior centred on the blend pulls such a step down:
  leave the good steps their own data.

* **A bad step: take the blend of the series at the steps whose own SNR is low** (``series.snr_flags``,
  ``series.hybrid``). On synthetic 16-step series with a truth (2026-12-08/09, 4 seeds each; 4 steps at D/r0 12, single
  or as a block of 4 with good sources 5-6 steps apart; truth the 8542 best frames or CHROMIS 4_1 restored with 165
  frames), the series of the example kept at the good steps and the flow blend of its good neighbours at the steps whose
  SNR (``noise.step_snr``) is below half the median gave the bad steps 0.222 / 0.230 / 0.239 against 0.246 / 0.262 / 0.318
  for the series alone (single steps / block, 8542 truth / block, CHROMIS truth), the good steps unchanged. On the blocks
  the SNR found exactly the bad steps in every seed; ``flag_steps``, which compares a step with the blend of its
  neighbours, found the single ones but missed bad steps and flagged good ones on the CHROMIS truth. On real data half the median flags too
  much (the 8542 example: 6, 16, 17, 45, 47, 48, where only 16 is clearly bad; CHROMIS 4_1 and 1_2: 47 besides 43-46). A
  quarter of the median, the default since 2026-12-09, flags 16 and 47 on the 8542 example and 43-46 on CHROMIS, as the seeing
  proxy, and still found every D/r0 12 step of the synthetic blocks of 4 and 6 (4 seeds each), no good step flagged; the
  margin is thin when many steps are bad (one seed of the block of 6: threshold 1.01 times a bad step's SNR; 0.2 of the
  median missed it). Steps at D/r0 8 stay with the series, where the blend was no better on average. With
  fitted PSFs the burst of a bad step adds nothing the blend does not carry: the PSFs of a step at D/r0 12 are fitted 1.3-1.9
  times too strong in MTF. Whether the burst would add something when the Sun changes faster between steps than on these
  truths is not measured.

* **The Gaussian-process prior on a step** (``Deconvolution.add_object_prior``, ``series.restore_gp``; experimental).
  Each step fitted alone with O ~ N(blend of the good neighbours, how far a step strays from such a blend), the idea
  being to take the burst where it is good and the neighbours where it is not. Written naively it tied the series (bad
  steps 0.244 against 0.245); it needs four terms. The mean must be undone of its restorations' filter, otherwise the fit
  inflates the PSFs of good steps to match a soft mean (MTF 1.26-1.39 times the true one). Where the mean carries no
  information the variance must be the object's own power, not the flat s_u (with s_u the posterior let the noise
  through: 0.605). The PSFs need the evidence, not the profiled loss (+ log(s2 + C sum|S|^2)). The fitted PSFs' error goes
  in as noise. With all four: 0.225, the level of the plain blend (0.222), so the theory holds. But it does not beat the
  blend at bad steps nor the series at good ones on any truth tried (CHROMIS truth: bad 0.248-0.264, good 0.162-0.168
  against 0.143 for the series). A model error proportional to the object's power, which helped with the true PSFs, ruined
  the fit with fitted ones (bad steps 0.428).


Judging a result without a truth
--------------------------------

* None of the measures that need no truth picks the best configuration better than simply using 128-pixel patches:
  over 241 scenes and 6 configurations, the configuration picked by the best of them (the Fourier ring correlation
  between two halves of the burst, combined with the :math:`\chi^2` at low frequencies) has on average an error 15.5 %
  above the best one, against 5.1 % for fixing 128-pixel patches.
* The :math:`\chi^2` at high frequencies misleads: the better the fit there, the worse the object (it fits the noise).
  And with 64-pixel patches, fitting longer lowers the loss while the object gets worse.
* For PSFs, the error of each frame's :math:`|{\rm OTF}|` does not predict how good the object will be (rank
  correlation −0.18); the transfer error :math:`R = \sum \hat T^* T / \sum |\hat T|^2` does (+0.71 on real crops,
  +0.88 on synthetic scenes), and is the one ``benchmarks/`` reports. When the marginal fit runs to the end, for
  instance, the per-frame error is at its lowest while the object and the transfer error are at their worst.


Tried and not adopted
---------------------

* **Restricting the wavefront to the directions the data determine** (``psf.nullspace_d_r0``, with
  ``psf.nullspace_threshold``; experimental, off by default, see :ref:`configuration`): it helps synthetic scenes
  (mean error 0.265 → 0.235 over 13 scenes, −11 %) but makes the real sunspot worse at D/r0 5 (+9 %, 6 of 6 scenes),
  with worse PSFs in 3 of 4 groups (64-pixel patches, joint loss). With 128-pixel patches it is worse still on the
  real scenes (+14 %). Leave it off unless your data are tested with ``benchmarks/``.
* A power-law object spectrum in the joint loss instead of the constant ``s_u_joint``: at best it ties the constant
  (0.268 against 0.267, better in 7 of 13 synthetic scenes); every other variant is worse (0.29 to 0.45) and gives
  worse PSFs.
* Weighting each frame by its own noise in the loss: the object gets worse (0.604 → 0.759 with Adam, 0.586 → 0.718
  with LBFGS; 32-pixel scenes with a different noise per frame, 5 scenes).
* An anchor weighted per frequency by how far a good step is from the blend of its neighbours (s2 / P(step - blend),
  the Bayesian weight of the blend as a prior): 0.02-0.2 frames at 0.02-0.3 of the cutoff, where one frame already
  says more than the blend, and up to the cap beyond 0.5, where the restorations have no power. On the synthetic
  series the bad steps got worse (0.242 -> 0.254, 0.243 -> 0.275), the same shape scaled to 30 frames at 0.1 of the
  cutoff tied the anchor of weight 30 (0.212 / 0.211 against 0.209 / 0.211), and the anchor kept in the returned object
  broke it (2.1-2.4 times the truth's amplitude at 0.5-0.7) (2026-12-08). The anchor of weight 30 works by selecting
  the PSFs, not as a prior on the object.
* A port of the ``scharmer`` filter to the GPU: the same masks, but slower (479 ms against 19 ms on an Apple GPU,
  30 patches) because its flood fill is sequential. ``garrote`` runs on the GPU and is up to 10 times faster than
  ``scharmer`` with many patches.


Around the example as it ships: what does not improve it
--------------------------------------------------------

Measured on 24 scenes chosen to be hard (real crops at D/r0 5 and 10, and anisoplanatic real crops), 128-pixel
patches, the example's configuration as the reference; each number is the mean of the per-scene changes. A second
start perturbed by :math:`10^{-3}` rad moves these scenes by ±7.3 % on average, so smaller changes are not results.

* **Stride.** 64 instead of 32 halves the time but loses with anisoplanatism (+5 to +11 %). Use a stride that tiles
  the field: with 48 on 256-pixel scenes the last rows are not covered by any patch.
* **Coupling.** ``lambda`` 10, 100 or 300 and coupling 5 or 20 modes instead of 10: no gain (−0.0 to +5.9 %). 96-pixel
  patches with a stronger coupling (30, 100, 300) are worse (+8 to +11 %) and their PSFs much worse (transfer error
  +26 to +29 %).
* **Longer fits** (15 or 20 outer iterations, ``lbfgs_max_iter`` 30), **a stronger object prior** (``s_u_joint`` auto
  times 2) and, the other way round, a weaker one (times 0.5, +12 %): the first two help the isoplanatic real crops
  (−3 to −16 %) and hurt the anisoplanatic ones (+4 to +25 %). With the PSF varying inside the patch, fitting more
  closely fits that variation instead of the object.
* **Fewer iterations, for speed**: 8 outer iterations (+3.8 %), ``lbfgs_max_iter`` 15 (+3.5 %); 6 iterations or
  ``lbfgs_max_iter`` 10 are much worse (+13 to +14 %). Intermediate prior levels (auto times 0.75 or 1.5) and a
  higher object cutoff (0.98/0.995) do not help either.
* **Mode annealing.** All modes from the start, or ending at 30 % or 90 % of the iterations, or a sigmoid schedule:
  worse (+3.5 to +16 %) than the linear 10–60 % of the example.
* **Loss filter** ``lowpass``: +2.6 % and 2.8 times slower. **Object cutoff** 0.85/0.90 or 0.90/0.95: no gain.
* **Two starts** (the usual one and a perturbed one), keeping the better whole fit or the better start per patch:
  no gain (−0.1 / +0.2 %), 1.5 times slower. The example's zero start had no failed scene; the failures of the
  perturbed start were caught, but there was nothing to catch in the zero start.
* **Down-weighting frames with a large residual** (iterative reweighting): +1.8 %, worse in 18 of 24 scenes.
* **A Kolmogorov prior on the wavefront coefficients**: +8.6 %, worse in 19 of 24.

With the true PSFs the object would be 30 to 48 % better on the real and anisoplanatic scenes (13 % at D/r0 3 and
6 to 8 % on the synthetic ones): the PSF estimate is what limits the result, not the object filter.

Where the time goes: on a T4, a fit of 25 patches of 128 pixels with 12 frames takes 6.8 s, of which evaluating the
PSFs and the loss is a third, in about 25 evaluations per outer iteration; the rest is mostly the gradients and the
line search of LBFGS. Faster fits need fewer evaluations, not a cheaper loss.

A time-series window is different: a window of the time example (5 steps, 2 objects, 25 patches, 12 frames) took
85.8 s on an idle T4, almost all of it element-by-element passes over the frames on the GPU (73 s of GPU time; the
FFTs are 7 % of it). The loss computed sums, a mask and a filtered object it then threw away, and weighted frames and SNR
weights that do not change during the fit; without them the window takes 74.4 s, the same result bit for bit. The
fixed-pattern removal, on the CPU, runs its chunks of bursts in parallel (2.0 → 0.8 s per object). Two objects at the
same wavelength (wide band and line) share their PSFs, computed once: the window takes 60.5 s. That changes the rounding
only, the gradient of the shared PSFs being summed before the PSF chain: on 12 two-object 49-step series with a truth the
mean object error changed by −0.10 % (wide band) and +0.05 % (line), the worst series by +1.0 %, the spread between a
T4 and a V100S. Rewriting |x|² as re² + im² or keeping the time solve's off-diagonal real does not give the same bits.

What limits the result: the PSF inside a patch
----------------------------------------------

With less noise the example's object gets *worse* on scenes whose seeing changes across the field, while the object
from the true PSFs gets better (24 hard scenes; anisoplanatic real crops at D/r0 5: 0.129 → 0.204 when the noise
goes from 0.02 to 0.0005, against 0.067 → 0.042 with the true PSFs). Twice the frames barely help (−0 to −14 %). The
limit is the model, one PSF per patch, not the noise or the number of frames: the cleaner the data, the more the fit
follows the variation of the PSF inside the patch.

* A stronger object prior at low noise does not help (+3.6 to +8 %).
* The data term of the joint loss is divided by the noise variance and the coupling is not, so at low noise the
  coupling is relatively weaker. Scaling ``lambda`` up helps on the screen scenes below a noise of about 0.005
  (−3 to −5 %), not at 0.01 or 0.04, and on hold-out scenes the gain shrinks to −1.5 to −2.4 %, inside the noise
  floor. ``lambda`` 30 is kept at every noise level.
* ``DeconvolutionSV`` (a PSF that varies across the field) with ``examples/spot_sv_8542/nmf_sv.yaml`` as it is: 18 to
  38 % worse than the example on the anisoplanatic real crops, and 4 to 5 times slower at 150 iterations. It is not
  tuned (its own loss, Adam, the object as a free variable); this is a starting point, not a verdict. That speed was
  measured before its grid of modes was interpolated with two matrix products and its object warped with integer
  shifts: ``examples/spot_sv_8542`` now takes 17 s for 150 iterations instead of 36 s (``ngrid_modes`` 8) or 129 s
  (``ngrid_modes`` 2) on a V100S, with the same objects within the run-to-run spread it had, and two fits are equal
  bit for bit.
