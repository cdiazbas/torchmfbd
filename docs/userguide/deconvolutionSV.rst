.. include:: ../code_name
.. _configuration:


Spatially variant deconvolution
===============================

Introduction
------------

Deconvolutions when the PSF is not constant across the field of view can be carried out using the ``torchmfbd.DeconvolutionSV`` class
without any mosaicking. However, we note that mosaicking can still be used to reduce the memory footprint of the deconvolution.

This approach uses an expansion of the PSF in a suitable basis. We recommend to use the basis obtained using 
NMF, non-negative matrix factorization (``nmf``), although |torchmfbd| also offers the use of a basis computed
using PCA, principal component analysis, which does not impose non-negativity on the PSF (``pca``).

Computing the basis
-------------------

The basis is obtained numerically by computing many PSFs for Kolmogorov turbulence and then calculating a
suitable basis from the training set. |torchmfbd| offers the possibility to compute the basis automatically
and saved in a file. To this end, just do:

::

    basis = torchmfbd.Basis(n_pixel=128,
                 wavelength=8542.0,
                 diameter=100.0,
                 pix_size=0.059,
                 central_obs=0.0,
                 n_modes=150,
                 r0_min=15.0,
                 r0_max=50.0)
    
    basis.compute(type='nmf', n=1000, n_iter=400, verbose=0)

The ``torchmfbd.Basis`` class has the following parameters:

* ``n_pixel``: number of pixels in the image of the PSF. Try to keep this as small as possible while allowing all PSFs to fit inside the image (tip-tilt will be removed so you only need to be sure that the speckle of the centered PSF fit in the image).
* ``wavelength``: wavelength of the observation in Angstroms.
* ``diameter``: diameter of the telescope in cm
* ``pix_size``: pixel size in arcseconds
* ``central_obs``: central obscuration of the telescope in cm
* ``n_modes``: number of modes in the output basis
* ``r0_min``: minimum Fried parameter in cm used to compute the PSFs of Kolmogorov turbulence.
* ``r0_max``: maximum Fried parameter in cm used to compute the PSFs of Kolmogorov turbulence.

A typical NMF basis set looks like this:

.. image:: ../basis_8542_nmf.png
    :width: 600px
    :align: center


Example
-------

Once the basis is computed, you can carry out the deconvolution. At the moment, all objects have to 
share the wavelength and no diversity is alloed, but we are working on extending |torchmfbd| to allow for them.
The following example shows how to deconvolve a field of view with two objects without a diversity channel. The field of view
is deconvolved in one single patch. First we define a 
configuration file that controls the general behavior of the deconvolution. This configuration file can also
be defined in the code as a dictionary:

::

    telescope:
        diameter: 100.0
        central_obscuration : 0.0

    images:
        n_pixel : 128
        wavelength : 8542.0
        pix_size : 0.059
        apodization_border : 6

    object1:
        wavelength : 8542.0
        image_filter: tophat
        cutoff : [0.75, 0.80]

    object2:
        wavelength : 8542.0
        image_filter: tophat
        cutoff : [0.75, 0.80]
        
    optimization:
        gpu : 0
        transform : softplus
        softplus_scale : 1000.0        
        lr_obj : 0.02
        lr_tt : 0.003
        lr_modes : 0.08

    regularization:
        smooth1:
            variable: tiptilt
            lambda: 0.01
        smooth2:
            variable: modes
            lambda: 0.01
        iuwt1:
            variable : object
            lambda : 0.0
            nbands : 5

    psf:
        model : nmf        
        nmax_modes : 150
        filename: '../basis/nmf_8542_n_150_r0_5_30.npz'
        ngrid_modes: 2

    initialization:
        object : contrast
        modes_std : 0.0

    annealing:
        type: none
        start_pct : 0.0
        end_pct : 0.85

The deconvolution can be carried out by the following code:

::

    decSI = torchmfbd.DeconvolutionSV('spot_8542_nmf.yaml')

    # Patchify and add the frames
    for i in range(2):                
        decSI.add_frames(frames[:, i, :, :, :], id_object=i, id_diversity=0, diversity=0.0)


    decSI.deconvolve(simultaneous_sequences=1,
                     n_iterations=10,
                     batch_size=12)
        
    obj = [None] * 2
    for i in range(2):
        obj[i] = decSI.obj[i].cpu().numpy()

    fig, ax = pl.subplots(nrows=2, ncols=2, figsize=(10, 10))
    for i in range(2):
        ax[0, i].imshow(frames[0, i, 0, :, :])
        ax[1, i].imshow(obj[i][0, :, :])
        
First, we instantiate the ``torchmfbd.DeconvolutionSV`` class with the configuration file. We then add the frames 
object by object, indicating the index of the object ``id_object`` and the index of the
diversity channel ``id_diversity``. Note that, |torchmfbd| does not yet allow for adding diversity or objects at
different wavelengths properly. In this case, we have two objects and no diversity channel, so we set ``id_diversity=0`` and
``diversity=0.0``.

The deconvolution is carried out by calling the ``deconvolve`` method. The method takes several arguments:

* ``simultaneous_sequences``: The number of patches to deconvolve simultaneously. If you have plenty of VRAM, you can increase this number to speed up the deconvolution.
* ``n_iterations``: The number of iterations to carry out.
* ``batch_size``: The batch size to use when dealing with the bursts.

The object: fitted or eliminated
--------------------------------

By default the object is one more variable of the fit, updated by the optimizer together with the tip-tilt and the
modes (``optimization.object: joint``). With ``optimization.object: eliminated`` it is not a variable: for the current
PSFs the synthetic frames are linear in the object, so the weighted MSE plus a Wiener prior is a quadratic in the object,
and its minimum is solved at every step by conjugate gradients. The tip-tilt and the modes then move along the gradient
of this profile loss, which at the solved object is the gradient of the loss with the object held fixed (Danskin). The
optimizer sees only the PSF parameters, so ``lr_obj`` is not used. The options are:

* ``object`` : ``joint`` (the default) or ``eliminated``.
* ``object_prior_scale`` : scale ``c`` of the Wiener prior ``c n^2 sigma^2 / P(f)``, with ``sigma^2`` the mean noise
  variance of the burst and ``P(f)`` the azimuthal mean of the power of its mean frame (default 0.03). ``P(f)`` is the
  power of the object times the mean MTF squared, so with ``c = 1`` the prior is too strong at high frequencies by
  that factor and the object comes out smooth; ``c = 0`` lets the noise through. On the 8542 burst of the example the
  restored power at half the cutoff is 0.9, 7, 14 and 20 times that of the best frame for ``c`` = 1, 0.1, 0.03 and 0.01;
  0.03 keeps the small scales without the noise texture of 0.01.
* ``object_cg_tol`` : the conjugate gradients stop when the residual is this fraction of the right-hand side (default 1e-3).
* ``object_cg_maxiter`` : at most this many conjugate-gradient iterations per step (default 60). The preconditioner is
  the circulant approximation of the normal operator, probed again every 10 steps; with it a step takes 1 to 2
  iterations once the fit has settled.

The conjugate gradients need a quadratic, so the object regularizations of the ``regularization`` block are not used
with ``eliminated`` (a warning says so). The cost is about that of ``joint`` (100 s per 256-px scene, 150
iterations, on a Tesla T4).

A note on the synthetic benchmark scenes (``benchmarks/scenes.py``): their truth is the sharpest raw frame of the
example's burst, an image already blurred by the seeing, so a restoration that recovers more small-scale structure
than that frame counts it as error, and the rms error is dominated by the large scales. On those scenes the object error
through a hard mask at 0.75 of the cutoff is 0.134 with ``joint``, and with ``eliminated`` and the coefficient prior
below it falls as ``c`` grows (0.149, 0.121, 0.105, 0.102 for ``c`` = 0.01, 0.03, 0.1, 0.3) while the small scales
are lost. The default 0.03 is chosen on the real burst, not on that error.

The synthetic frames are prepared as the observed ones: the frames are apodized after the seeing has blurred them
(the mean, or the plane with ``images.remove_gradient_apodization``, taken out, then the window), so the model blurs the
object and applies the window to the result. The object itself is not apodized, and is returned without the window.

A prior on the PSF coefficients
-------------------------------

With ``psf.coefficients_prior: 1.0`` the NMF coefficients of every node and frame, as fractions of a PSF of unit area,
get a Gaussian prior: the mean and covariance of the coefficients of the PSFs the basis was trained on (the ``coeffs``
array that ``torchmfbd.Basis`` saves with the basis), with a ridge of 1e-3 of the largest eigenvalue. The prior is in
the units of the MSE, scaled by the mean noise variance of the burst, so the weight 1 is the Bayesian one; 0 (the
default) switches it off. Without it the 150 free coefficients of a node fit noise: started at the true PSFs, a fit
drifts to sharper PSFs with a lower loss than the truth.

On the six synthetic D/r0 = 5 scenes (as above, with ``c`` = 0.1) the object error is 0.119 with ``object:
eliminated`` and 0.105 with the prior as well; with ``c`` = 0.03, 0.124 and 0.121. With ``object: joint`` the prior
does not help (0.148 with and without it, measured before the window was moved after the blur). The example
``examples/spot_sv_8542/spot_8542_nmf_sv_eliminated.py`` (configuration ``nmf_sv_eliminated.yaml``) uses the
eliminated object with ``c = 0.03`` and the prior.

Output
------

Once the deconvolution is finished, several attributes are available in the deconvolution object:

* ``obj``: The deconvolved objects.
* ``tiptilt_lr``: The spatially variant tiptilt coefficients 
* ``tiptilt_hr``: The spatially variant tiptilt coefficients interpolated to the full field of view
* ``modes_lr``: The spatially variant modal coefficients 
* ``modes_hr``: The spatially variant modal coefficients interpolated to the full field of view
