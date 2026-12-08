import warnings
import numpy as np
import scipy.optimize as opt
import torchmfbd.util as util
import torch
import torch.nn.functional as F
from torchmfbd.deconvolution import Deconvolution
from torchmfbd.warp import warp_by_shifts
from tqdm import tqdm
from einops import rearrange
from collections import OrderedDict

class DeconvolutionSV(Deconvolution):
    def __init__(self, config):
                
        super().__init__(config)
        
        # self.ngrid_modes = config['ngrid_modes']
        self.psf_model = self.config['psf']['model']

        # Model first: zernike/kl/vae configurations have no psf.filename
        if self.psf_model.lower() not in ['pca', 'nmf']:
            raise Exception(f"Spatially variant deconvolution cannot be used with PSF model {self.psf_model}")

        # Settings of the spatially invariant class that this class does not use: said, not refused,
        # because shared configuration files carry them
        ignored = []
        if self.loss_type != 'joint':
            ignored.append(f"optimization.loss_type = {self.loss_type} (the loss is a weighted MSE)")
        if self.config['optimization'].get('filter_loss', 'wiener') != 'wiener':
            ignored.append(f"optimization.filter_loss = {self.config['optimization']['filter_loss']}")
        if self.use_jitter != 'none':
            ignored.append(f"psf.jitter = {self.use_jitter}")
        for item in ignored:
            msg = f"DeconvolutionSV does not use {item}; the setting is ignored"
            self.logger.warning(msg)
            warnings.warn(msg, UserWarning)

        self.basis_file = self.config['psf']['filename']
        self.ngrid_modes = self.config['psf']['ngrid_modes']

        # PSF model parameterized with the PSF
        if (self.psf_model.lower() in ['pca', 'nmf']):

            self.logger.info(f"PSF model: linear direct expansion")

            if (self.psf_model.lower() not in ['pca', 'nmf']):
                raise Exception(f"Unknown basis {self.basis}")
            
            # PSF modes       
            self.logger.info(f"  * Using {self.psf_model.lower()} modes")
            self.logger.info(f"     - Reading PSF modes from {self.basis_file}...")
            f = np.load(self.basis_file)

            # Extract wavelength, diameter, pixel size, and central obscuration from the file with the modes
            if self.config['images']['wavelength'] != f['info'][0]:
                raise Exception(f"Wavelength mismatch: {self.config['images']['wavelength']} vs {f['info'][0]}")
            if self.config['telescope']['diameter'] != f['info'][1]:
                raise Exception(f"Diameter mismatch: {self.config['telescope']['diameter']} vs {f['info'][1]}")
            if self.config['images']['pix_size'] != f['info'][2]:
                raise Exception(f"Pixel size mismatch: {self.config['images']['pix_size']} vs {f['info'][2]}")
            if self.config['telescope']['central_obscuration'] != f['info'][3]:
                raise Exception(f"Central obscuration mismatch: {self.config['telescope']['central_obscuration']} vs {f['info'][3]}")

            n_psf = int(np.sqrt(f['basis'].shape[1]))
            if f['basis'].shape[0] < self.n_modes:
                raise ValueError(f"The basis file has {f['basis'].shape[0]} modes but psf.nmax_modes requests {self.n_modes}")
            self.logger.info(f"  * Size of basis PSF modes {n_psf}x{n_psf}...")        
            self.logger.info(f"  * Number of modes {self.n_modes}...")            
            
            self.psf_modes = f['basis'][0:self.n_modes, :].reshape((self.n_modes, n_psf, n_psf))
            self.psf_diffraction = f['psf_diffraction']        

            # Unified resize strategy: Pad or crop PSF modes to the size of the image BEFORE normalization
            if n_psf > self.npix:
                self.psf_modes = self.psf_modes[:, n_psf//2 - self.npix//2 : n_psf//2 + self.npix//2, n_psf//2 - self.npix//2 : n_psf//2 + self.npix//2]
                self.psf_diffraction = self.psf_diffraction[n_psf//2 - self.npix//2 : n_psf//2 + self.npix//2, n_psf//2 - self.npix//2 : n_psf//2 + self.npix//2]
            elif n_psf < self.npix:
                pad = (self.npix - n_psf) // 2
                self.psf_modes = np.pad(self.psf_modes, ((0, 0), (pad, pad), (pad, pad)), mode='constant')
                self.psf_diffraction = np.pad(self.psf_diffraction, ((pad, pad), (pad, pad)), mode='constant')

            if (self.psf_model.lower() == 'pca'):
                self.logger.info(f"Computing PCA coefficients of diffraction PSF")
                self.coeffs_diffraction = np.sum(self.psf_modes * self.psf_diffraction[None, ...], axis=(1, 2))
                self.modes_init = np.copy(self.coeffs_diffraction)

            if (self.psf_model.lower() == 'nmf'):
                # 'Fat wing' exponent, as in the spatially invariant class
                basis_power = self.config['psf'].get('basis_power', 1.0)
                if basis_power != 1.0:
                    self.logger.info(f"  * Applying 'fat wing' power: {basis_power}")
                    self.psf_modes = (self.psf_modes + 1e-12)**basis_power

                # Normalize the modes to unit area (an all-zero mode stays zero)
                self.psf_modes /= (np.sum(self.psf_modes, axis=(1, 2), keepdims=True) + 1e-12)

                self.logger.info(f"Computing NMF coefficients of diffraction PSF")            
                                        
                self.coeffs_diffraction, _ = opt.nnls(self.psf_modes.reshape((self.n_modes, self.npix**2)).T, self.psf_diffraction.flatten())
                
                # Since the diffraction PSF is already normalized to unit area, the sum of the inferred coefficients must be 1
                # We renormalize the coefficients to ensure that
                self.coeffs_diffraction /= np.sum(self.coeffs_diffraction)
                            
                min_coeff = np.min(self.coeffs_diffraction[self.coeffs_diffraction > 0])
                ind = np.where(self.coeffs_diffraction == 0)[0]
                self.modes_init = np.copy(self.coeffs_diffraction)
                self.modes_init[ind] = 0.1 * min_coeff * np.random.rand(len(ind))

            # Gaussian prior on the coefficients of each node and frame: the mean and covariance of the coefficients of
            # the training PSFs, as fractions of unit area (the quantity the fit uses), with a ridge of 1e-3 of the
            # largest eigenvalue. Its weight psf.coefficients_prior = 1 is the Bayesian one (see deconvolve)
            self.coefficients_prior = float(self.config['psf'].get('coefficients_prior', 0.0))
            if self.coefficients_prior < 0:
                raise ValueError(f"psf.coefficients_prior must be >= 0, got {self.coefficients_prior}")
            if self.coefficients_prior > 0:
                if self.psf_model.lower() != 'nmf':
                    raise ValueError("psf.coefficients_prior needs the nmf model (coefficients that are fractions of the PSF)")
                if 'coeffs' not in f.files:
                    raise ValueError(f"psf.coefficients_prior needs the coefficients of the training PSFs ('coeffs') in {self.basis_file}")
                if basis_power != 1.0:
                    self.logger.warning("psf.coefficients_prior is computed from the atoms before the 'fat wing' power")
                c = f['coeffs'][:, 0:self.n_modes] * f['basis'][0:self.n_modes, :].sum(axis=1)[None, :]
                q = c / np.sum(c, axis=1, keepdims=True)
                cov = np.cov(q.T)
                cov += 1e-3 * np.linalg.eigvalsh(cov).max() * np.eye(self.n_modes)
                self.prior_mean = torch.tensor(q.mean(axis=0).astype('float32')).to(self.device)
                self.prior_precision = torch.tensor(np.linalg.inv(cov).astype('float32')).to(self.device)
                self.logger.info(f"  * Prior on the coefficients from {q.shape[0]} training PSFs, weight {self.coefficients_prior:g}")
        else:
            raise Exception(f"Spatially variant deconvolution cannot be used with PSF model {self.psf_model}")
                          
                    
        if (self.ngrid_modes != self.npix):
            self.logger.info(f"  * Using tiptilt and modes of size {self.ngrid_modes}x{self.ngrid_modes} and bilinear interpolation")
        else:
            self.logger.info(f"  * Using tiptilt and modes of size {self.ngrid_modes}x{self.ngrid_modes}")        

        # Shift the modes and diffraction PSF to later compute FFTs
        self.psf_modes = np.fft.ifftshift(self.psf_modes, axes=(1, 2))
        self.psf_diffraction = np.fft.ifftshift(self.psf_diffraction) 
                                                            
        # Move all relevant quantities to GPU
        self.psf_modes = torch.tensor(self.psf_modes.astype('float32')).to(self.device)
        self.psf_modes_fft = torch.fft.rfft2(self.psf_modes)                            
        self.modes_init = torch.tensor(self.modes_init.astype('float32'))

        # Learning rates
        self.lr_tiptilt = self.config['optimization']['lr_tt']
        self.logger.info(f"Optimization")
        self.logger.info(f"  * lr_obj  ={self.lr_obj}")
        self.logger.info(f"  * lr_tt   ={self.lr_tiptilt}")
        self.logger.info(f"  * lr_modes={self.lr_modes}")
        self.logger.info(f"  * Scale of softplus {self.config['optimization']['softplus_scale']}...")

        # The object: a variable of the fit, updated by the optimizer with the PSFs (joint), or eliminated (eliminated):
        # for the current PSFs the frames are linear in the object, so the weighted MSE plus a Wiener prior is a quadratic
        # whose minimum is solved at every step, and the step on the PSFs is the gradient of that profile loss (Danskin)
        self.object_mode = str(self.config['optimization'].get('object', 'joint')).lower()
        if self.object_mode not in ('joint', 'eliminated'):
            raise ValueError(f"optimization.object must be joint or eliminated, got {self.object_mode}")
        # P(f) of the Wiener prior is the power of the blurred mean frame, the object's times the mean MTF^2, so the
        # prior is too strong at high frequencies by that factor: 0.03 keeps the small scales without letting noise in
        self.object_prior_scale = float(self.config['optimization'].get('object_prior_scale', 0.03))
        self.object_cg_tol = float(self.config['optimization'].get('object_cg_tol', 1e-3))
        self.object_cg_maxiter = int(self.config['optimization'].get('object_cg_maxiter', 60))
        if self.object_prior_scale < 0 or self.object_cg_tol <= 0 or self.object_cg_maxiter < 1:
            raise ValueError("optimization.object_prior_scale must be >= 0, object_cg_tol > 0 and object_cg_maxiter >= 1")
        self.logger.info(f"  * Object {self.object_mode}" + (f" (Wiener prior x{self.object_prior_scale:g}, CG to {self.object_cg_tol:g}, at most {self.object_cg_maxiter} iterations)" if self.object_mode == 'eliminated' else ""))

    def define_basis(self):

        self.rho = [None] * self.n_o
        self.diffraction_limit = [None] * self.n_o
        self.cutoff = [None] * self.n_o
        self.image_filter = [None] * self.n_o

        # First locate unique wavelengths. We will use the same basis for the same wavelength
        ind_wavelengths = []
        unique_wavelengths = []

        for i in range(self.n_o):
            self.cutoff[i] = self.config[f'object{i+1}']['cutoff']
            self.image_filter[i] = self.config[f'object{i+1}']['image_filter']
            w = self.config[f'object{i+1}']['wavelength']
            if w not in unique_wavelengths:
                unique_wavelengths.append(w)
            
            ind_wavelengths.append(unique_wavelengths.index(w))

        # Now iterate over all unique wavelengths and associate the basis
        # to the corresponding object
        for i in range(len(unique_wavelengths)):

            wavelength = unique_wavelengths[i]
                    
            # Compute the diffraction limit and the frequency grid
            cutoff = self.config['telescope']['diameter'] / (wavelength * 1e-8) / 206265.0
            freq = np.fft.fftfreq(self.npix, d=self.config['images']['pix_size']) / cutoff
            
            xx, yy = np.meshgrid(freq, freq)
            rho = np.sqrt(xx ** 2 + yy ** 2).astype('float32')
            rho = torch.tensor(rho).to(self.device)

            diffraction_limit = wavelength * 1e-8 / self.config['telescope']['diameter'] * 206265.0

            self.logger.info(f"Wavelength {i} ({wavelength} A)")
            self.logger.info(f"  * Diffraction: {diffraction_limit} arcsec")
            self.logger.info(f"  * Diffraction (x1.22): {1.22 * diffraction_limit} arcsec")

            for j in range(self.n_o):
                if ind_wavelengths[j] == i:
                    self.rho[j] = rho
                    self.diffraction_limit[j] = diffraction_limit                

        return

    def fft_filter_image(self, obj, mask_diffraction):
        """
        Filter the object in Fourier space: the FFT of the object times the Fourier filter, transformed back. This
        removes the structures above the cutoff of the filter. The object is not apodized: the window belongs to the
        frames, after the blur (see prepare_synthetic).
        """
        return torch.fft.ifft2(torch.fft.fft2(obj) * mask_diffraction[None, ...]).real

    def prepare_synthetic(self, syn):
        """
        The synthetic frames prepared as util.apodize prepared the observed ones, after the blur: with
        images.remove_gradient_apodization the plane was subtracted from the frames and the model frames, made from an
        object without that plane, are only multiplied by the window; otherwise the mean is taken out, the window
        applied and the mean put back.
        """
        if self.remove_gradient_apodization:
            return syn * self.window
        mn = torch.mean(syn, dim=(-1, -2), keepdim=True)
        return (syn - mn) * self.window + mn

    def compute_syn(self, ns, nf, obj_filtered, tiptilt, modes, infer_tiptilt, infer_modes, i_o):
        """
        Compute the synthetic image based on the inferred object, tip-tilt, and modes.
        Receives tiptilt and modes already interpolated to full (npix x npix) resolution.

        Parameters:
        im (torch.Tensor): Input image tensor of shape (ns, no, nf, nx, ny).
        obj_filtered (torch.Tensor): Filtered object tensor.
        tiptilt (torch.Tensor): Tip-tilt tensor, already at npix resolution.
        modes (torch.Tensor): Modes tensor, already at npix resolution.
        infer_tiptilt (bool): Whether tip-tilt is being inferred.
        infer_modes (bool): Flag indicating whether to infer modes or simply apply tip-tilt.

        Returns:
        torch.Tensor: Synthetic image tensor.
        """

        nx, ny = self.npix, self.npix
                
        # Apply tip-tilt to the object by applying a warp with the pixel-dependent optical flow
        if infer_tiptilt:
            tmp_obj = obj_filtered[:, None, None, :, :].expand(ns, nf, 1, self.npix, self.npix)
            tmp_obj = rearrange(tmp_obj, 'b nf no nx ny -> (b nf) no nx ny')
            tmp_tt = rearrange(tiptilt, 'b nf d nx ny -> (b nf) d nx ny')
            obj_tt = warp_by_shifts(tmp_obj, tmp_tt)
            obj_tt = rearrange(obj_tt, '(b nf) no nx ny -> b no nf nx ny', b=ns)

            del tmp_obj, tmp_tt
        else:
            obj_tt = obj_filtered[:, None, None, :, :].expand(ns, 1, nf, self.npix, self.npix)
            
        # Now apply the effect of the high order modes
        if infer_modes:
            
            # If we are using NMF, we need to force the coefficients to be non-negative
            # and also normalize by their sum to force the PSF to have unit area
            if self.psf_model.lower() == 'nmf':                
                scale = self.config['optimization'].get('softplus_scale', 1.0)
                modes_nn = F.softplus(scale * modes) / scale
                                
                modes_unitarea = modes_nn / (torch.sum(modes_nn, dim=2, keepdims=True) + 1e-12)
                
                del modes_nn
            else:
                modes_unitarea = modes
            
            # Compute the product of the object and the modes (the window comes after the blur, in prepare_synthetic)
            # shape: (ns, nf, 1, n_modes, nx, ny) * (ns, 1, nf, n_modes, nx, ny) -> 6D
            obj_tt_expanded = obj_tt[:, :, :, None, :, :] * modes_unitarea[:, None, :, :, :, :]
            
            # Compute convolution of current object with the PSF modes using rfft2
            obj_tt_modes_fft = torch.fft.rfft2(obj_tt_expanded)
            
            # Optimization: Sum in Fourier domain using einsum to avoid 6D memory allocation
            # By linearity: sum_m IFFT(X_m * H_m) == IFFT(sum_m X_m * H_m)
            # syn_ft shape: (ns, no, nf, freq_x, freq_y_half)
            syn_ft = torch.einsum('b...mxy, mxy -> b...xy', obj_tt_modes_fft, self.psf_modes_fft)
            syn = torch.fft.irfft2(syn_ft, s=(self.npix, self.npix))

            del obj_tt_modes_fft, obj_tt_expanded, syn_ft

            # In the case of the PCA basis, we need to normalize by the
            # convolution of the modes with the PCA basis
            if self.psf_model.lower() == 'pca':
                # Compute convolution using rfft2, summing in Fourier domain using einsum
                modes_norm_fft = torch.fft.rfft2(modes)
                norm_ft = torch.einsum('b...mxy, mxy -> b...xy', modes_norm_fft, self.psf_modes_fft)
                norm = torch.fft.irfft2(norm_ft, s=(self.npix, self.npix))
                
                syn = syn / norm

                del norm, norm_ft, modes_norm_fft

        else:
            syn = obj_tt
            modes_unitarea = None

        # The frames were apodized after the seeing blurred them: the synthetic frames are prepared the same way
        syn = self.prepare_synthetic(syn)
        
        return syn[:, 0, ...], tiptilt, modes_unitarea

    def data_loss(self, i_o, obj, tiptilt_hr, modes_hr, frames, weight, batches, infer_tiptilt=True, infer_modes=True):
        """
        The weighted MSE of object i_o as deconvolve() computes it: the object through the image filter, the synthetic
        frames of compute_syn, the mean of weight * (syn - frames)^2 per batch of frames, summed over the batches.

        Returns the loss and the filtered object.
        """
        n_seq = obj.shape[0]
        if self.image_filter[i_o] == 'tophat':
            obj_filtered = self.fft_filter_image(obj, self.mask_diffraction_th[i_o])
        else:
            obj_filtered = obj
        loss = torch.tensor(0.0).to(self.device)
        for ind in batches:
            syn, _, _ = self.compute_syn(n_seq, len(ind), obj_filtered, tiptilt_hr[:, ind, ...], modes_hr[:, ind, ...],
                                         infer_tiptilt, infer_modes, i_o)
            loss += torch.mean(weight[:, ind, None, None] * (syn - frames[:, ind, :, :])**2)
        return loss, obj_filtered

    def wiener_prior(self, frames, sigma, n_batches):
        """
        The object prior of the eliminated object, (object_prior_scale / (n_seq n_f n^4 / n_batches)) sum_f lambda(f) |FFT o(f)|^2
        with lambda = n^2 sigma^2 / P(f): sigma^2 the mean noise variance of the sequence, P(f) the azimuthal mean of
        the power of its mean frame. P(f) is the object's power times the mean MTF^2, so the prior is on the strong side
        at high frequencies. The scale makes it comparable to the MSE, a mean over the frames of a batch.

        Returns lambda (n_seq, n, n), zero at f = 0, and the scale.
        """
        n_seq, n_f, n, _ = frames.shape
        mean_frame = torch.mean(frames, dim=1)
        power = torch.abs(torch.fft.fft2(mean_frame - torch.mean(mean_frame, dim=(-1, -2), keepdim=True)))**2
        f = torch.fft.fftfreq(n, device=frames.device)
        ring = torch.clamp((torch.sqrt(f[:, None]**2 + f[None, :]**2) * n).round().long(), max=n).flatten()
        ring = ring[None, :].expand(n_seq, -1)
        total = torch.zeros(n_seq, n + 1, device=frames.device).scatter_add_(1, ring, power.reshape(n_seq, -1))
        count = torch.zeros(n_seq, n + 1, device=frames.device).scatter_add_(1, ring, torch.ones_like(power).reshape(n_seq, -1))
        profile = total / torch.clamp(count, min=1)
        floor = torch.stack([p[p > 0].min() for p in profile])
        profile = torch.maximum(profile, floor[:, None])
        s2 = torch.mean(sigma**2, dim=1)
        lam = n**2 * s2[:, None] / torch.gather(profile, 1, ring)
        lam = lam.reshape(n_seq, n, n)
        lam[:, 0, 0] = 0.0
        return lam, self.object_prior_scale * n_batches / (n_seq * n_f * n**4)

    def object_gradient(self, i_o, obj, tiptilt_hr, modes_hr, frames, weight, batches, lam, scale, infer_tiptilt, infer_modes):
        """Gradient with respect to the object of the weighted MSE plus the Wiener prior, the PSFs held fixed."""
        obj = obj.detach().requires_grad_(True)
        loss, _ = self.data_loss(i_o, obj, tiptilt_hr.detach(), modes_hr.detach(), frames, weight, batches, infer_tiptilt, infer_modes)
        loss = loss + scale * torch.sum(lam * torch.abs(torch.fft.fft2(obj))**2)
        return torch.autograd.grad(loss, obj)[0]

    def object_preconditioner(self, grad, like):
        """
        Symbol of the circulant approximation of the normal operator of the object: its response to an impulse at the
        centre of the field, per sequence. `grad` maps an object (shaped as `like`) to the gradient of the quadratic; as
        the gradient is affine in the object, grad(e) - grad(0) is the operator applied to e.
        """
        n = self.npix
        zero = torch.zeros_like(like)
        e = zero.clone()
        e[:, n // 2, n // 2] = 1.0
        h = grad(e) - grad(zero)
        symbol = torch.fft.fft2(torch.roll(h, shifts=(-(n // 2), -(n // 2)), dims=(-2, -1))).real
        return torch.clamp(symbol, min=1e-6 * torch.amax(torch.abs(symbol), dim=(-1, -2), keepdim=True))

    def solve_object(self, obj, grad, symbol):
        """
        The minimum of the quadratic by conjugate gradients preconditioned with the circulant symbol, from obj, until
        the residual is object_cg_tol of the right-hand side or after object_cg_maxiter iterations.

        Returns the object, the number of iterations and the residual relative to the right-hand side.
        """
        def prec(r):
            return torch.fft.ifft2(torch.fft.fft2(r) / symbol).real
        rhs = torch.linalg.norm(grad(torch.zeros_like(obj)))
        g = grad(obj)
        r = -g
        z = prec(r)
        p = z.clone()
        rz = torch.sum(r * z)
        k = 0
        while k < self.object_cg_maxiter and torch.linalg.norm(r) > self.object_cg_tol * rhs:
            Ap = grad(obj + p) - g
            alpha = rz / (torch.sum(p * Ap) + 1e-30)
            obj = obj + alpha * p
            g = g + alpha * Ap
            r = r - alpha * Ap
            z = prec(r)
            rz_new = torch.sum(r * z)
            p = z + (rz_new / rz) * p
            rz = rz_new
            k += 1
        return obj.detach(), k, float(torch.linalg.norm(r) / (rhs + 1e-30))

    def coefficient_prior(self, modes, s2, n_batches):
        """
        The Gaussian prior on the coefficients in the units of the MSE: the MSE is a mean of weight * (syn - frames)^2,
        weight = s2 / sigma^2 with s2 the mean noise variance of the sequence, so it is (2 s2 / M) times the
        log-likelihood chi^2 / 2, M = n_seq n_f n^2 / n_batches pixels per mean. The prior -log p = 1/2 sum dq^T S^-1 dq
        enters with the same factor: (s2 / M) sum over sequences, frames and nodes of dq^T S^-1 dq, times
        psf.coefficients_prior (1 = the Bayesian weight).

        modes: (n_seq, n_f, n_modes, gy, gx) before the softplus; s2: (n_seq,).
        """
        scale = self.config['optimization'].get('softplus_scale', 1.0)
        q = F.softplus(scale * modes) / scale
        q = q / (torch.sum(q, dim=2, keepdim=True) + 1e-12)
        dq = rearrange(q, 'b nf nm gy gx -> b (nf gy gx) nm') - self.prior_mean
        maha = torch.sum((dq @ self.prior_precision) * dq, dim=(1, 2))
        n_seq = modes.shape[0]
        return self.coefficients_prior * torch.sum(s2 * maha) * n_batches / (n_seq * self.n_f * self.npix**2)

    def grids_to_pixels(self, tiptilt, modes, n_seq):
        """Tip-tilt and modes from their grids to the pixels of the patch, as the optimization loop spreads them."""
        if self.ngrid_modes == self.npix:
            return tiptilt, modes
        tmp = rearrange(tiptilt, 'b nf d nx ny -> (b nf) d nx ny')
        tiptilt_hr = rearrange(util.upsample_bilinear(tmp, (self.npix, self.npix)), '(b nf) d nx ny -> b nf d nx ny', b=n_seq)
        tmp = rearrange(modes, 'b nf nm nx ny -> (b nf) nm nx ny')
        modes_hr = rearrange(util.upsample_bilinear(tmp, (self.npix, self.npix)), '(b nf) nm nx ny -> b nf nm nx ny', b=n_seq)
        return tiptilt_hr, modes_hr

    def deconvolve(self,
                   simultaneous_sequences=1,
                   infer_tiptilt=True, 
                   infer_modes=True, 
                   tiptilt_init=None,
                   n_iterations=20,
                   batch_size=64):
        
        """
        Perform spatially variant deconvolution on a set of frames.
        
        Parameters:
        -----------
        simultaneous_sequences : int, optional
            The number of sequences to process simultaneously. Default is 1.
        infer_tiptilt : bool, optional
            Whether to infer tip-tilt. Default is True.
        infer_modes : bool, optional
            Whether to infer modes. Default is True.
        tiptilt_init : torch.Tensor, optional
            Initial tip-tilt values. Default is None.
        n_iterations : int, optional
            Number of iterations for the optimization. Default is 20.
        batch_size : int, optional
            Batch size for processing frames. Default is 64.
        
        Returns:
        --------
        obj : numpy.ndarray
            The deconvolved object.
        tiptilt_infer : numpy.ndarray
            The inferred tip-tilt values.
        tiptilt : numpy.ndarray
            The final tip-tilt values.
        modes_infer : numpy.ndarray
            The inferred modes.
        modes : numpy.ndarray
            The final modes.
        coeffs_diffraction : numpy.ndarray
            The coefficients of diffraction.
        losses : list
            The list of loss values during optimization.
        psf_modes : numpy.ndarray
            The point spread function modes.
        """
        
        _, self.n_f, self.n_x, self.n_y = self.frames[0].shape

        self.logger.info(f" ***************************************")
        self.logger.info(f" *** SPATIALLY VARIANT DECONVOLUTION ***")
        self.logger.info(f" ***************************************")

        # Combine all frames
        self.frames_apodized, self.diversity, self.init_frame_diversity, self.sigma, self.plane = self.combine_frames()

        # Precompute the FFT of the frames to speed up potential object updates
        self.frames_ft = [None] * self.n_o
        for i in range(self.n_o):
            self.frames_ft[i] = torch.fft.fft2(self.frames_apodized[i], norm=self.fft_norm)

        # Define all basis
        self.define_basis()

        # The PSF basis has no wavefront to add a defocus to, and the loop fits n_f frames per object
        for i in range(self.n_o):
            if len(self.init_frame_diversity[i]) > 1:
                raise ValueError(f"Phase diversity ({len(self.init_frame_diversity[i])} channels for object {i}) is not available in DeconvolutionSV")

        # Fill the list of frames and apodize the frames if needed
        for i in range(self.n_o):
            self.frames_apodized[i] = self.frames_apodized[i].to(self.device)
            self.diversity[i] = self.diversity[i].to(self.device)
            self.sigma[i] = self.sigma[i].to(self.device)
            self.frames_ft[i] = self.frames_ft[i].to(self.device)
            if self.remove_gradient_apodization:
                self.plane[i] = self.plane[i].to(self.device)
            
        self.logger.info(f"Frames")        
        for i in range(self.n_o):
            n_seq, n_f, n_x, n_y = self.frames_apodized[i].shape
            self.logger.info(f"  * Object {i}")            
            self.logger.info(f"     - Number of sequences {n_seq}...")
            self.logger.info(f"     - Number of frames {n_f}...")
            self.logger.info(f"     - Number of diversity channels {len(self.diversity[i])}...")
            for j, ind in enumerate(self.init_frame_diversity[i]):
                self.logger.info(f"       -> Diversity {j} = {self.diversity[i][ind]}...")
            self.logger.info(f"     - Size of frames {n_x} x {n_y}...")
                
        self.finite_difference = util.FiniteDifference().to(self.device)
        self.set_regularizations()

        # The eliminated object has the Wiener prior only: the conjugate gradients need a quadratic
        if self.object_mode == 'eliminated' and len(self.index_regularization['object']) > 0:
            msg = "DeconvolutionSV with optimization.object = eliminated does not use the object regularizations; they are ignored"
            self.logger.warning(msg)
            warnings.warn(msg, UserWarning)

        # Compute the diffraction masks
        self.compute_diffraction_masks()
        
        # Annealing schedules — values are mode counts (same convention as SI NMF path)
        n_anneal = max(2, (self.n_modes - 2) // 5)
        modes = np.linspace(2, self.n_modes, n_anneal).astype(int)
        self.anneal = self.compute_annealing(modes, n_iterations)

        # If the regularization parameter is a scalar, we assume that it is the same for all objects
        for reg in self.regularization:
            if reg.type == 'iuwt':                
                if not isinstance(reg.lambda_reg, list):
                    reg.lambda_reg = [reg.lambda_reg] * self.n_o


        self.batch_size = batch_size
        
        # self.sigma = sigma
        # self.weight = 1.0 / sigma
      
        
        #--------------------------------
        # Start optimization
        #--------------------------------

        # Split sequences in batches
        ind = np.arange(n_seq)

        n_seq_total = n_seq

        # Split the sequences in groups of simultaneous sequences to be computed in parallel
        ind = np.array_split(ind, np.ceil(n_seq / simultaneous_sequences))        

        n_sequences = len(ind)

        self.modes_lr_seq = [None] * n_sequences
        self.modes_hr_seq = [None] * n_sequences
        self.tiptilt_lr_seq = [None] * n_sequences
        self.tiptilt_hr_seq = [None] * n_sequences
        self.loss = [None] * n_sequences        
        self.obj_seq = [None] * n_sequences
                
        for i_seq, seq in enumerate(ind):

            if len(seq) > 1:
                self.logger.info(f"Processing sequences [{seq[0]+1},{seq[-1]+1}]/{n_seq_total}")
            else:
                self.logger.info(f"Processing sequence {seq[0]+1}/{n_seq_total}")

            frames_apodized_seq = []
            frames_ft = []
            sigma_seq = []
            weight_seq = []
            for i in range(self.n_o):
                frames_apodized_seq.append(self.frames_apodized[i][seq, ...])
                frames_ft.append(self.frames_ft[i][seq, ...])
                sigma_seq.append(self.sigma[i][seq, ...])
                s2_mean = torch.mean(self.sigma[i][seq, ...]**2, dim=1, keepdim=True)
                weight_seq.append(s2_mean / (self.sigma[i][seq, ...]**2 + 1e-10))

            # Sequences in this batch: tip-tilt and modes are allocated per batch
            n_seq = len(seq)
                        
            # Initial estimation of the object: average of all frames
            if self.config['initialization']['object'].lower() == 'average':
                self.logger.info(f"Using the mean of the frames as initialization")
                obj = []
                for i in range(self.n_o):
                    obj.append(torch.mean(frames_apodized_seq[i], dim=1))
                    if not self.remove_gradient_apodization:
                        obj[i] /= torch.mean(obj[i])
                
            # Select the frame with the highest contrast
            if self.config['initialization']['object'].lower() == 'contrast':
                self.logger.info(f"Using the frame with highest contrast as initialization")

                obj = []
                for i in range(self.n_o):
                    if self.remove_gradient_apodization:
                        contrast = torch.std(frames_apodized_seq[i], dim=(-1, -2))
                    else:
                        contrast = torch.std(frames_apodized_seq[i], dim=(-1, -2)) / torch.mean(frames_apodized_seq[i], dim=(-1, -2))
                    
                    best = torch.argmax(contrast, dim=1)
                    obj.append(frames_apodized_seq[i][torch.arange(n_seq), best, ...])
                    if not self.remove_gradient_apodization:
                        obj[i] /= torch.mean(obj[i])
                                            
            
            if infer_tiptilt and infer_modes:
                self.logger.info("Optimizing object, tip-tilt, and modes...")
            if infer_tiptilt and not infer_modes:
                self.logger.info("Optimizing object and tip-tilt...")
                
            # Initialization of the tip-tilt            
            if tiptilt_init is None:
                tiptilt = torch.zeros((n_seq, self.n_f, 2, self.ngrid_modes, self.ngrid_modes))
            else:
                tiptilt = tiptilt_init[seq, ...]
            
            # Initialization of the modes
            # account for softplus_scale: x = inv_softplus(tmp * scale) / scale
            scale = self.config['optimization'].get('softplus_scale', 1.0)
            
            # Safe inverse softplus: for large values x ~= y, for small values use the log formula
            threshold = 20.0
            if self.psf_model.lower() == 'nmf':
                modes_val = torch.where(self.modes_init * scale > threshold, 
                                      self.modes_init, 
                                      torch.log(torch.exp(self.modes_init * scale) - 1.0 + 1e-10) / scale)
            else:
                # PCA coefficients are signed and enter compute_syn untransformed
                modes_val = self.modes_init.clone()
            
            modes = modes_val[None, None, :, None, None].repeat((n_seq, self.n_f, 1, self.ngrid_modes, self.ngrid_modes))
            
            # Variables to be optimized
            obj_infer = []
            for i in range(self.n_o):
                obj_infer.append(obj[i].clone().detach().to(self.device).requires_grad_(True))
            modes_infer = modes.clone().detach().to(self.device).requires_grad_(True)
            tiptilt_infer = tiptilt.clone().detach().to(self.device).requires_grad_(True)
            
            # Parameters to be optimized
            if self.object_mode == 'joint':
                parameters = [{'params': obj_infer, 'lr': self.lr_obj}, {'params': modes_infer, 'lr': self.lr_modes}, {'params': tiptilt_infer, 'lr': self.lr_tiptilt}]
            else:
                # The object is solved, not stepped: the optimizer sees the PSF parameters only
                parameters = [{'params': modes_infer, 'lr': self.lr_modes}, {'params': tiptilt_infer, 'lr': self.lr_tiptilt}]
                frame_batches = np.array_split(np.arange(self.n_f), np.ceil(self.n_f / self.batch_size))
                prior = [self.wiener_prior(frames_apodized_seq[i], sigma_seq[i], len(frame_batches)) for i in range(self.n_o)]
                symbol = [None] * self.n_o
                self.cg_iterations = []
                self.cg_residuals = []

                def object_grad(i, tt_hr, md_hr):
                    return lambda o: self.object_gradient(i, o, tt_hr, md_hr, frames_apodized_seq[i], weight_seq[i], frame_batches,
                                                          prior[i][0], prior[i][1], infer_tiptilt, infer_modes)

                def eliminate(tt_lr, md_lr, probe):
                    """The objects for the PSFs of tt_lr, md_lr (the grids): minimum of the MSE plus the Wiener prior."""
                    with torch.no_grad():
                        tt_hr, md_hr = self.grids_to_pixels(tt_lr.detach(), md_lr.detach(), n_seq)
                    for i in range(self.n_o):
                        grad = object_grad(i, tt_hr, md_hr)
                        if probe or symbol[i] is None:
                            symbol[i] = self.object_preconditioner(grad, obj_infer[i])
                        obj_infer[i], k, rel = self.solve_object(obj_infer[i].detach(), grad, symbol[i])
                        self.cg_iterations.append(k)
                        self.cg_residuals.append(rel)

                obj_infer = [o.detach() for o in obj_infer]

            # Define the optimizer and the scheduler
            optimizer = torch.optim.AdamW(parameters)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 3*n_iterations)            
            
            self.logger.info("Starting optimization...")

            losses = []
        
            t = tqdm(range(n_iterations))
                    
            for loop in t:
                                    
                optimizer.zero_grad(set_to_none=True)

                # The eliminated object: solved for the current PSFs (the preconditioner probed again every 10 steps)
                if self.object_mode == 'eliminated':
                    eliminate(tiptilt_infer, modes_infer, probe=(loop % 10 == 0))

                # Partition the frames in batches
                indices = np.arange(self.n_f)
                
                indices = np.array_split(indices, np.ceil(self.n_f / self.batch_size))               

                # Accumulate the MSE loss for all batches
                loss_mse = torch.tensor(0.0).to(self.device)
                loss_tiptilt = torch.tensor(0.0).to(self.device)
                loss_modes = torch.tensor(0.0).to(self.device)
                loss_obj = torch.tensor(0.0).to(self.device)

                # Interpolate tiptilt and modes once per optimizer step (PERF-SV-A)
                # tiptilt_infer/modes_infer don't change across frame batches within a step.
                if self.ngrid_modes != self.npix:
                    tmp = rearrange(tiptilt_infer, 'b nf d nx ny -> (b nf) d nx ny')
                    tiptilt_hr = util.upsample_bilinear(tmp, (self.npix, self.npix))
                    tiptilt_hr = rearrange(tiptilt_hr, '(b nf) d nx ny -> b nf d nx ny', b=n_seq)
                    del tmp

                    tmp = rearrange(modes_infer, 'b nf nm nx ny -> (b nf) nm nx ny')
                    modes_hr = util.upsample_bilinear(tmp, (self.npix, self.npix))
                    modes_hr = rearrange(modes_hr, '(b nf) nm nx ny -> b nf nm nx ny', b=n_seq)
                    del tmp
                else:
                    tiptilt_hr = tiptilt_infer
                    modes_hr = modes_infer

                obj_filtered = [None] * self.n_o
                for i in range(self.n_o):
                    # Filter the object in the Fourier domain
                    if self.image_filter[i] == 'tophat':                        
                        obj_filtered[i] = self.fft_filter_image(obj_infer[i], self.mask_diffraction_th[i])
                    else:
                        obj_filtered[i] = obj_infer[i]
                    
                for i in range(self.n_o):
                    for j, ind in enumerate(indices):
                                                
                        # Compute the synthetic images
                        syn, tiptilt, modes = self.compute_syn(n_seq, len(ind),
                                                                             obj_filtered[i], 
                                                                             tiptilt_hr[:, ind, ...],
                                                                             modes_hr[:, ind, ...],
                                                                             infer_tiptilt, 
                                                                             infer_modes,
                                                                             i)
                                                
                        # Compute the MSE loss                        
                        loss_mse += torch.mean(weight_seq[i][:, ind, None, None] * (syn - frames_apodized_seq[i][:, ind, :, :])**2)
                
                # Regularization
                # Tip-tilt regularization                
                for index in self.index_regularization['tiptilt']:                    
                    loss_tiptilt += self.regularization[index](tiptilt_infer)

                # Modes regularization                
                for index in self.index_regularization['modes']:
                    loss_modes += self.regularization[index](modes_infer)

                # Prior on the coefficients, with the mean noise variance of each sequence (averaged over the objects)
                if self.coefficients_prior > 0:
                    s2_prior = torch.stack([torch.mean(sigma_seq[i]**2, dim=1) for i in range(self.n_o)]).mean(dim=0)
                    loss_modes += self.coefficient_prior(modes_infer, s2_prior, len(indices))

                # Object regularization (the eliminated object's prior is reported only: it has no gradient for the PSFs here)
                if self.object_mode == 'joint':
                    for index in self.index_regularization['object']:
                        loss_obj += self.regularization[index](obj_filtered)
                else:
                    with torch.no_grad():
                        for i in range(self.n_o):
                            loss_obj += prior[i][1] * torch.sum(prior[i][0] * torch.abs(torch.fft.fft2(obj_infer[i]))**2)

                # Total loss
                loss = loss_mse + loss_tiptilt + loss_modes + loss_obj

                # Backward pass
                loss.backward()
                
                # Update the parameters
                optimizer.step()
                
                # Update the learning rate
                scheduler.step()
                
                
                # Do some printing
                if self.handle is not None:
                    gpu_usage = f'{self.handle.gpu_utilization()}'            
                    memory_usage = f'{self.handle.memory_used() / 1024**2:4.1f}/{self.handle.memory_total() / 1024**2:4.1f} MB'
                    memory_pct = f'{self.handle.memory_used() / self.handle.memory_total() * 100.0:4.1f}%'
                else:
                    gpu_usage = '0.0'
                    memory_usage = '0.0/0.0 MB'
                    memory_pct = '0.0%'
                
                if self.object_mode == 'joint':
                    current_lr_obj = optimizer.param_groups[0]['lr']
                    current_lr_modes = optimizer.param_groups[1]['lr']
                else:
                    current_lr_obj = 0.0
                    current_lr_modes = optimizer.param_groups[0]['lr']

                tmp = OrderedDict()
                if self.cuda:
                    tmp['gpu'] = f'{gpu_usage} %'
                    tmp['mem'] = f'{memory_usage} ({memory_pct})'
                tmp['lrm'] = f'{current_lr_modes:8.6f}'
                tmp['lro'] = f'{current_lr_obj:8.6f}'                
                tmp['contrast'] = f'{torch.std(obj_filtered[0]) / torch.mean(obj_filtered[0]) * 100.0:7.4f}'
                tmp['minmax'] = f'{torch.min(obj_filtered[0]):7.4f}/{torch.max(obj_filtered[0]):7.4f}'
                tmp['LMSE'] = f'{loss_mse.item():8.6f}'
                tmp['LTT'] = f'{loss_tiptilt.item():8.6f}'
                tmp['LMOD'] = f'{loss_modes.item():8.6f}'
                tmp['LOBJ'] = f'{loss_obj.item():8.6f}'
                tmp['L'] = f'{loss.item():8.6f}'
                if self.object_mode == 'eliminated':
                    tmp['CG'] = f'{self.cg_iterations[-1]}'

                t.set_postfix(ordered_dict = tmp)

                losses.append(loss.detach())

            self.loss[i_seq] = torch.stack(losses)

            # The eliminated object for the final PSFs (the loop's last one belongs to the PSFs before the last step)
            if self.object_mode == 'eliminated':
                eliminate(tiptilt_infer, modes_infer, probe=True)
                for i in range(self.n_o):
                    if self.image_filter[i] == 'tophat':
                        obj_filtered[i] = self.fft_filter_image(obj_infer[i], self.mask_diffraction_th[i])
                    else:
                        obj_filtered[i] = obj_infer[i]

            if self.psf_model.lower() == 'nmf':
                scale = self.config['optimization'].get('softplus_scale', 1.0)
                modes_infer = F.softplus(scale * modes_infer) / scale
                # modes_infer = F.relu(modes_infer, inplace=False)
                modes_infer /= (torch.sum(modes_infer, dim=2, keepdims=True) + 1e-12)

            # Final interpolation of the tiptilt and modes to the appropriate sizes
            if (self.ngrid_modes != self.npix):                
                tmp = rearrange(tiptilt_infer, 'b nf d nx ny -> (b nf) d nx ny')
                tiptilt = util.upsample_bilinear(tmp, (self.npix, self.npix))
                tiptilt = rearrange(tiptilt, '(b nf) d nx ny -> b nf d nx ny', b=n_seq)

                del tmp

                tmp = rearrange(modes_infer, 'b nf nm nx ny -> (b nf) nm nx ny')
                modes = util.upsample_bilinear(tmp, (self.npix, self.npix))
                modes = rearrange(modes, '(b nf) nm nx ny -> b nf nm nx ny', b=n_seq)

                del tmp
            else:
                tiptilt = tiptilt_infer
                modes = modes_infer

            # Add back the gradient plane that was subtracted during apodization
            # Mirrors base class compute_object: out_filter[i] += plane[i][:, 0, :, :]
            if self.remove_gradient_apodization:
                for i in range(self.n_o):
                    obj_filtered[i] = obj_filtered[i] + self.plane[i][seq, 0, :, :]

            # Denormalize the object and the frames and move to the CPU
            self.obj_seq[i_seq] = [obj_filtered[i].detach() for i in range(self.n_o)]                                    
            self.tiptilt_lr_seq[i_seq] = tiptilt_infer.detach()
            self.tiptilt_hr_seq[i_seq] = tiptilt.detach()
            self.modes_lr_seq[i_seq] = modes_infer.detach()
            self.modes_hr_seq[i_seq] = modes.detach()
                                    
        self.loss = torch.cat(self.loss, dim=0)
        self.tiptilt_lr = torch.cat(self.tiptilt_lr_seq, dim=0)
        self.tiptilt_hr = torch.cat(self.tiptilt_hr_seq, dim=0)
        self.modes_lr = torch.cat(self.modes_lr_seq, dim=0)
        self.modes_hr = torch.cat(self.modes_hr_seq, dim=0)
        
        self.obj = [None] * self.n_o

        for i in range(self.n_o):
            tmp = [self.obj_seq[j][i] for j in range(n_sequences)]
            self.obj[i] = torch.cat(tmp, dim=0)        
            
        return
    
if __name__ == '__main__':
    pass