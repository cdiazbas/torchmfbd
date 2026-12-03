import torch

def warp(image, flow_AB, mode='bilinear'):
    """
    Warps an image using the provided flow field.

    Args:
        image (torch.Tensor): The input image tensor of shape (B, C, H, W), where B is the batch size,
                              C is the number of channels, H is the height, and W is the width.
        flow_AB (torch.Tensor): The flow field tensor of shape (B, 2, H, W) representing the displacement
                                vectors for each pixel in the image.
        device (torch.device): The device on which the tensors are allocated (e.g., 'cpu' or 'cuda').

    Returns:
        torch.Tensor: The warped image tensor of shape (B, C, H, W).
    """
    
    B, C, H, W = image.size()

    xx = torch.arange(0, W).view(1,-1).repeat(H,1)

    yy = torch.arange(0, H).view(-1,1).repeat(1,W)

    xx = xx.view(1,1,H,W).repeat(B,1,1,1)

    yy = yy.view(1,1,H,W).repeat(B,1,1,1)

    grid = torch.cat((xx,yy),1).float().to(image.device)

    vgrid = grid + flow_AB

    del xx, yy, grid

    # Normalise pixel coordinates with the convention of align_corners=False (pixel centres at
    # (2x+1)/W - 1), so that a zero flow is the identity. 2x/(W-1) - 1 belongs to align_corners=True;
    # mixed with False it magnifies the image by W/(W-1) and resamples it off the pixel centres.
    vgrid[:,0,:,:] = (2.0*vgrid[:,0,:,:] + 1.0) / W - 1.0

    vgrid[:,1,:,:] = (2.0*vgrid[:,1,:,:] + 1.0) / H - 1.0

    warped_image = torch.nn.functional.grid_sample(image, 
                                                   vgrid.permute(0,2,3,1), 
                                                   mode=mode, 
                                                   padding_mode='reflection', 
                                                   align_corners=False)

    return warped_image

def warp_affine(image, affine, mode='bilinear', padding_mode='reflection', return_grid=False):
    """
    Warps an image using the provided affine matrix.

    Args:
        image (torch.Tensor): The input image tensor of shape (H, W) where H is the height, and W is the width.
        flow_AB (torch.Tensor): The affine transformation matrix of shape (2, 3)        

    Returns:
        torch.Tensor: The warped image tensor of shape (H, W).
    """
        
    tmp = torch.nn.functional.affine_grid(affine, image.shape, align_corners=False)        
    warped_image = torch.nn.functional.grid_sample(image, 
                                                   tmp, 
                                                   mode=mode, 
                                                   padding_mode=padding_mode, 
                                                   align_corners=False)
    if return_grid:
        return warped_image, tmp
    else:
        return warped_image


def _pad_symmetric(x, p):
    """Extends (B, C, H, W) by p <= H, W pixels on each side by symmetry about the edge (pixel -1 = pixel 0)."""
    x = torch.cat([x[..., :p].flip(-1), x, x[..., -p:].flip(-1)], dim=-1)
    return torch.cat([x[..., :p, :].flip(-2), x, x[..., -p:, :].flip(-2)], dim=-2)


def _shift_weights(f, d, n):
    """Bilinear weights of the n integer shifts 0 ... n - 1 for offsets d and fractions f, and their derivatives with
    respect to f: two (n, B, H, W) tensors."""
    s = torch.arange(n, device=f.device, dtype=f.dtype).view(n, 1, 1, 1)
    at, nxt = (d == s).to(f.dtype), (d + 1 == s).to(f.dtype)
    return (1 - f) * at + f * nxt, nxt - at


class _ShiftSum(torch.autograd.Function):
    """
    out[b, c, y, x] = sum_{a, s} Y_a[b, y, x] X_s[b, y, x] pad[b, c, p + oy[b] + y + a, p + ox[b] + x + s], with the
    gradients written as sums of slices.
    """

    @staticmethod
    def _cut(pad, oy, ox, p, h, w):
        return torch.stack([pad[b, :, p + oy[b]:p + oy[b] + h, p + ox[b]:p + ox[b] + w] for b in range(pad.shape[0])])

    @staticmethod
    def forward(ctx, pad, fy, fx, dy, dx, oy, ox, ny, nx, p):
        H, W = fy.shape[-2:]
        base = _ShiftSum._cut(pad, oy, ox, p, H + ny - 1, W + nx - 1)
        Y, _ = _shift_weights(fy, dy, ny)
        X, _ = _shift_weights(fx, dx, nx)
        out = pad.new_zeros(pad.shape[0], pad.shape[1], H, W)
        for a in range(ny):
            row = torch.zeros_like(out)
            for s in range(nx):
                row += X[s][:, None] * base[..., a:a + H, s:s + W]
            out += Y[a][:, None] * row
        ctx.save_for_backward(pad, fy, fx, dy, dx)
        ctx.geometry = (oy, ox, ny, nx, p)
        return out

    @staticmethod
    def backward(ctx, g):
        pad, fy, fx, dy, dx = ctx.saved_tensors
        oy, ox, ny, nx, p = ctx.geometry
        H, W = fy.shape[-2:]
        hb, wb = H + ny - 1, W + nx - 1
        base = _ShiftSum._cut(pad, oy, ox, p, hb, wb)
        Y, dY = _shift_weights(fy, dy, ny)
        X, dX = _shift_weights(fx, dx, nx)
        gbase = torch.zeros_like(base) if ctx.needs_input_grad[0] else None
        gfy = torch.zeros_like(fy) if ctx.needs_input_grad[1] else None
        gfx = torch.zeros_like(fx) if ctx.needs_input_grad[2] else None
        for a in range(ny):
            for s in range(nx):
                if gbase is not None:
                    gbase[..., a:a + H, s:s + W] += (Y[a] * X[s])[:, None] * g
                if gfy is not None or gfx is not None:
                    gS = (g * base[..., a:a + H, s:s + W]).sum(1)
                    if gfy is not None:
                        gfy += dY[a] * X[s] * gS
                    if gfx is not None:
                        gfx += Y[a] * dX[s] * gS
        gpad = None
        if gbase is not None:
            gpad = torch.zeros_like(pad)
            for b in range(pad.shape[0]):
                gpad[b, :, p + oy[b]:p + oy[b] + hb, p + ox[b]:p + ox[b] + wb] = gbase[b]
        return gpad, gfy, gfx, None, None, None, None, None, None, None


def warp_by_shifts(image, flow_AB, max_shifts=64):
    """
    Warps an image with a flow field like warp(image, flow_AB, mode='bilinear'), but with gradients that repeat bit
    for bit on the GPU.

    The gradient of grid_sample with respect to the image scatters with atomic additions, whose order changes from run
    to run. Here the reflection of grid_sample (about -0.5 and n - 0.5, then clipped) is replaced by the image extended
    by symmetry, which gives the same samples, and the sampling point of each pixel, x + flow, is split into an
    integer offset and a fraction. The warp is then a sum over the integer shifts of the image, each with a per-pixel
    bilinear weight, and its gradients are sums of slices. The shifts are counted per frame, from the smallest offset
    of the frame: their number, (range of the y offsets + 2) x (range of the x offsets + 2), is set by how much the
    flow varies inside a frame, not by its size. Past max_shifts, or when the flow moves a pixel by more than the
    image size, the warp falls back to warp() and is not deterministic.

    The cost grows with the number of shifts: on a V100S, 12 frames of 256 x 256, forward and backward, 16 shifts take
    5 ms as grid_sample, 64 take 13 ms against 6 to 8 ms.

    Args:
        image (torch.Tensor): The input image tensor of shape (B, C, H, W).
        flow_AB (torch.Tensor): The flow field tensor of shape (B, 2, H, W), in pixels, x first.
        max_shifts (int, optional): The largest number of shifts per frame before falling back to warp(). Default is 64.

    Returns:
        torch.Tensor: The warped image tensor of shape (B, C, H, W).
    """
    B, C, H, W = image.size()
    xx = torch.arange(W, device=image.device, dtype=image.dtype).view(1, 1, W)
    yy = torch.arange(H, device=image.device, dtype=image.dtype).view(1, H, 1)

    # The normalised grid of warp() and grid_sample's unnormalisation, so that the coordinates round alike
    gx = (2.0 * (xx + flow_AB[:, 0]) + 1.0) / W - 1.0
    gy = (2.0 * (yy + flow_AB[:, 1]) + 1.0) / H - 1.0
    cx = ((gx + 1.0) * W - 1.0) / 2.0
    cy = ((gy + 1.0) * H - 1.0) / 2.0
    x0 = torch.floor(cx).detach()
    y0 = torch.floor(cy).detach()
    dx, dy = x0 - xx, y0 - yy

    lo = torch.stack([dy.amin(dim=(1, 2)), dx.amin(dim=(1, 2))])
    hi = torch.stack([dy.amax(dim=(1, 2)), dx.amax(dim=(1, 2))])
    lo_c, hi_c = lo.long().cpu(), hi.long().cpu()
    p = int(max(lo_c.abs().max(), (hi_c + 1).abs().max()))
    ny = int((hi_c[0] - lo_c[0]).max()) + 2
    nx = int((hi_c[1] - lo_c[1]).max()) + 2
    if p > min(H, W) or ny * nx > max_shifts:
        return warp(image, flow_AB, mode='bilinear')

    pad = _pad_symmetric(image, p)
    pad = torch.nn.functional.pad(pad, (0, nx, 0, ny))                  # room for the last cut, where the weights are 0
    return _ShiftSum.apply(pad, cy - y0, cx - x0, dy - lo[0].view(B, 1, 1), dx - lo[1].view(B, 1, 1),
                           lo_c[0].tolist(), lo_c[1].tolist(), ny, nx, p)
