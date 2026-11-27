"""Python bindings for custom Cuda functions"""

from typing import Optional, Tuple
import torch
from jaxtyping import Float, Int
from torch import Tensor
from torch.autograd import Function

import gsplat2d.cuda as _C

from .utils import bin_and_group_gaussians_fused

# Extras flags (must match config.h)
EXTRAS_NONE = 0
EXTRAS_RASTERIZE_T = 1 << 0
EXTRAS_RASTERIZE_UPSCALE_GRADS = 1 << 1
EXTRAS_RASTERIZE_XY_ABS = 1 << 2
EXTRAS_SOFTPLUS_CHOLESKY_DIAG = 1 << 3
EXTRAS_FOR_DOWNSCALE = 1 << 4
EXTRAS_SIGMOID_COLORS_OPACITIES = 1 << 5
# backward-only, set by _RasterizeGaussians.backward from ctx.needs_input_grad
EXTRAS_SKIP_V_XY = 1 << 6
EXTRAS_SKIP_V_COLORS = 1 << 7
EXTRAS_SKIP_V_OPACITY = 1 << 8
# out_img = (sum(alpha_i * c_i) + norm_eps * norm_background) / (sum(alpha_i) + norm_eps),
# dx/dy/dxy - derivatives of this quotient; not combinable with EXTRAS_RASTERIZE_T
EXTRAS_NORMALIZE_WEIGHTS = 1 << 9


def rasterize_gaussians_downscale_blend(
    xys: Float[Tensor, "*batch 2"],
    extents: Float[Tensor, "*batch 2"],
    conics: Float[Tensor, "*batch 3"],
    num_tiles_hit: Int[Tensor, "*batch 1"],
    colors: Float[Tensor, "*batch channels"],
    opacities: Optional[Float[Tensor, "*batch"]],
    img_height: int,
    img_width: int,
    block_width: int,
    num_images: int = 1,
    image_ids: Optional[Int[Tensor, "*batch"]] = None,
) -> Tuple[Tensor, Tensor]:
    """Rasterize with downscale-blend (moment-based transmittance tracking).

    Returns (out_img, out_T). No autograd backward — forward only.
    """
    assert block_width > 1 and block_width <= 16, "block_width must be between 2 and 16"
    if colors.dtype == torch.uint8:
        colors = colors.float() / 255

    if xys.ndimension() != 2 or xys.size(1) != 2:
        raise ValueError("xys must have dimensions (N, 2)")
    if colors.ndimension() != 2:
        raise ValueError("colors must have dimensions (N, D)")

    xys = xys.contiguous()
    extents = extents.contiguous()
    conics = conics.contiguous()
    colors = colors.contiguous()
    opacities_c = opacities.contiguous() if opacities is not None else None

    num_points = xys.size(0)
    tile_bounds = (
        (img_width + block_width - 1) // block_width,
        (img_height + block_width - 1) // block_width,
        1,
    )
    block = (block_width, block_width, 1)
    img_size = (img_width, img_height, 1)

    depths = torch.zeros_like(xys[..., 0], device=xys.device)

    num_intersects, gaussian_ids_grouped, tile_offsets = bin_and_group_gaussians_fused(
        num_points,
        xys,
        depths,
        extents,
        tile_bounds,
        block_width,
        num_images,
        image_ids,
    )

    if num_intersects < 1:
        out_img = torch.zeros(num_images, img_height, img_width, colors.shape[-1], device=xys.device)
        out_T = torch.zeros(num_images, img_height, img_width, 1, device=xys.device) if opacities is not None else torch.empty(0, device=xys.device)
        if num_images == 1:
            out_img = out_img.squeeze(0)
            if out_T.numel() > 0:
                out_T = out_T.squeeze(0)
        return out_img, out_T

    out_img, out_T, _final_idx = _C.rasterize_forward_downscale_blend(
        tile_bounds,
        block,
        img_size,
        num_images,
        num_intersects,
        gaussian_ids_grouped,
        tile_offsets,
        xys,
        conics,
        colors,
        opacities_c,
    )

    if num_images == 1:
        out_img = out_img.squeeze(0)
        if out_T is not None and out_T.numel() > 0:
            out_T = out_T.squeeze(0)

    return out_img, out_T


def rasterize_gaussians(
    xys: Float[Tensor, "*batch 2"],
    extents: Float[Tensor, "*batch 2"],
    conics: Float[Tensor, "*batch 3"],
    num_tiles_hit: Int[Tensor, "*batch 1"],
    colors: Float[Tensor, "*batch channels"],
    opacities: Optional[Float[Tensor, "*batch"]],
    img_height: int,
    img_width: int,
    block_width: int,
    num_images: int = 1,
    image_ids: Optional[Int[Tensor, "*batch"]] = None,
    extras: int = 0,
    norm_eps: float = 0.0,
    norm_background: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[Tensor, Tensor]:
    """Returns (out_img, out_T)"""

    assert block_width > 1 and block_width <= 16, "block_width must be between 2 and 16"
    if colors.dtype == torch.uint8:
        colors = colors.float() / 255

    if xys.ndimension() != 2 or xys.size(1) != 2:
        raise ValueError("xys must have dimensions (N, 2)")

    if colors.ndimension() != 2:
        raise ValueError("colors must have dimensions (N, D)")

    # Force disable upscale grads for this variant
    extras_no_upscale = extras & ~EXTRAS_RASTERIZE_UPSCALE_GRADS
    out_img, out_T, _, _, _, _, _, _ = _RasterizeGaussians.apply(
        xys.contiguous(),
        extents.contiguous(),
        conics.contiguous(),
        num_tiles_hit.contiguous(),
        colors.contiguous(),
        opacities.contiguous() if opacities is not None else None,
        img_height,
        img_width,
        block_width,
        num_images,
        image_ids,
        extras_no_upscale,
        norm_eps,
        norm_background,
    )
    return out_img, out_T


def rasterize_gaussians_full(
    xys: Float[Tensor, "*batch 2"],
    extents: Float[Tensor, "*batch 2"],
    conics: Float[Tensor, "*batch 3"],
    num_tiles_hit: Int[Tensor, "*batch 1"],
    colors: Float[Tensor, "*batch channels"],
    opacities: Optional[Float[Tensor, "*batch"]],
    img_height: int,
    img_width: int,
    block_width: int,
    num_images: int = 1,
    image_ids: Optional[Int[Tensor, "*batch"]] = None,
    extras: int = 0,
    norm_eps: float = 0.0,
    norm_background: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Returns (out_img, out_T, out_img_dx, out_img_dy, out_img_dxy, out_T_dx, out_T_dy, out_T_dxy)"""
    
    assert block_width > 1 and block_width <= 16, "block_width must be between 2 and 16"
    if colors.dtype == torch.uint8:
        colors = colors.float() / 255

    if xys.ndimension() != 2 or xys.size(1) != 2:
        raise ValueError("xys must have dimensions (N, 2)")

    if colors.ndimension() != 2:
        raise ValueError("colors must have dimensions (N, D)")

    return _RasterizeGaussians.apply(
        xys.contiguous(),
        extents.contiguous(),
        conics.contiguous(),
        num_tiles_hit.contiguous(),
        colors.contiguous(),
        opacities.contiguous() if opacities is not None else None,
        img_height,
        img_width,
        block_width,
        num_images,
        image_ids,
        extras,
        norm_eps,
        norm_background,
    )


class _RasterizeGaussians(Function):
    """Rasterizes 2D gaussians"""

    @staticmethod
    def forward(
        ctx,
        xys: Float[Tensor, "*batch 2"],
        extents: Float[Tensor, "*batch 2"],
        conics: Float[Tensor, "*batch 3"],
        num_tiles_hit: Int[Tensor, "*batch 1"],
        colors: Float[Tensor, "*batch channels"],
        opacities: Optional[Float[Tensor, "*batch"]],
        img_height: int,
        img_width: int,
        block_width: int,
        num_images: int,
        image_ids: Optional[Int[Tensor, "*batch"]],
        extras: int,
        norm_eps: float,
        norm_background: Tuple[float, float, float],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        num_points = xys.size(0)
        tile_bounds = (
            (img_width + block_width - 1) // block_width,
            (img_height + block_width - 1) // block_width,
            1,
        )
        block = (block_width, block_width, 1)
        img_size = (img_width, img_height, 1)

        depths = torch.zeros_like(xys[..., 0], device=xys.device)

        num_intersects, gaussian_ids_grouped, tile_offsets = bin_and_group_gaussians_fused(
            num_points,
            xys,
            depths,
            extents,
            tile_bounds,
            block_width,
            num_images,
            image_ids,
        )

        have_OPA = opacities is not None and opacities.numel() > 0
        have_T = bool(extras & EXTRAS_RASTERIZE_T)
        have_upscale = bool(extras & EXTRAS_RASTERIZE_UPSCALE_GRADS)
        have_norm = bool(extras & EXTRAS_NORMALIZE_WEIGHTS)

        if num_intersects < 1:
            out_img = torch.zeros(num_images, img_height, img_width, 3, device=xys.device)
            if have_norm:
                # no splats anywhere: (0 + eps * bg) / (0 + eps)
                out_img += torch.tensor(norm_background, device=xys.device)
            out_T = torch.ones(num_images, img_height, img_width, device=xys.device) if have_T else None
            if have_upscale:
                out_img_dx = torch.zeros(num_images, img_height, img_width, 3, device=xys.device)
                out_img_dy = torch.zeros(num_images, img_height, img_width, 3, device=xys.device)
                out_img_dxy = torch.zeros(num_images, img_height, img_width, 3, device=xys.device)
                out_T_dx = torch.zeros(num_images, img_height, img_width, device=xys.device) if have_T else None
                out_T_dy = torch.zeros(num_images, img_height, img_width, device=xys.device) if have_T else None
                out_T_dxy = torch.zeros(num_images, img_height, img_width, device=xys.device) if have_T else None
                out_S_xy_cross = torch.zeros(num_images, img_height, img_width, device=xys.device) if have_T else None
            else:
                out_img_dx = out_img_dy = out_img_dxy = None
                out_T_dx = out_T_dy = out_T_dxy = out_S_xy_cross = None
            final_idx = torch.zeros(num_images, img_height, img_width, device=xys.device)
            out_weights = None
        else:
            rasterize_fn = _C.rasterize_forward

            (out_img, out_img_dx, out_img_dy, out_img_dxy,
             out_T, out_T_dx, out_T_dy, out_T_dxy, out_S_xy_cross,
             out_weights, final_idx) = rasterize_fn(
                tile_bounds,
                block,
                img_size,
                num_images,
                num_intersects,
                gaussian_ids_grouped,
                tile_offsets,
                xys,
                conics,
                colors,
                opacities,
                extras,
                norm_eps,
                norm_background,
            )

        ctx.img_width = img_width
        ctx.img_height = img_height
        ctx.num_intersects = num_intersects
        ctx.block_width = block_width
        ctx.extras = extras
        ctx.num_images = num_images
        ctx.norm_eps = norm_eps

        ctx.save_for_backward(
            gaussian_ids_grouped,
            tile_offsets,
            xys,
            conics,
            colors,
            opacities if have_OPA else None,
            final_idx,
            out_T if have_T else None,
            out_T_dx if (have_T and have_upscale) else None,
            out_T_dy if (have_T and have_upscale) else None,
            out_T_dxy if (have_T and have_upscale) else None,
            out_S_xy_cross if (have_T and have_upscale) else None,
            # normalized outputs and {W, W_dx, W_dy, W_dxy}: the backward kernel chains through the quotient
            out_img if have_norm else None,
            out_img_dx if (have_norm and have_upscale) else None,
            out_img_dy if (have_norm and have_upscale) else None,
            out_img_dxy if (have_norm and have_upscale) else None,
            out_weights if have_norm else None,
        )

        if num_images == 1:
            out_img = out_img.squeeze(0)
            if have_T:
                out_T = out_T.squeeze(0)
            if have_upscale:
                out_img_dx = out_img_dx.squeeze(0)
                out_img_dy = out_img_dy.squeeze(0)
                out_img_dxy = out_img_dxy.squeeze(0)
                if have_T:
                    out_T_dx = out_T_dx.squeeze(0)
                    out_T_dy = out_T_dy.squeeze(0)
                    out_T_dxy = out_T_dxy.squeeze(0)

        return out_img, out_T, out_img_dx, out_img_dy, out_img_dxy, out_T_dx, out_T_dy, out_T_dxy

    @staticmethod
    def backward(ctx, v_out_img, v_out_T, v_out_img_dx, v_out_img_dy, v_out_img_dxy, v_out_T_dx, v_out_T_dy, v_out_T_dxy):
        img_height = ctx.img_height
        img_width = ctx.img_width
        num_intersects = ctx.num_intersects

        (
            gaussian_ids_grouped,
            tile_offsets,
            xys,
            conics,
            colors,
            opacities,
            final_idx,
            out_T,
            out_T_dx,
            out_T_dy,
            out_T_dxy,
            out_S_xy_cross,
            out_img,
            out_img_dx,
            out_img_dy,
            out_img_dxy,
            out_weights,
        ) = ctx.saved_tensors

        if num_intersects < 1:
            v_xy = torch.zeros_like(xys)
            v_xy_abs = torch.zeros_like(xys)
            v_conic = torch.zeros_like(conics)
            v_colors = torch.zeros_like(colors)
            v_opacity = torch.zeros_like(opacities) if opacities is not None else None

        else:
            rasterize_fn = _C.rasterize_backward

            # skip gradients of forward inputs that do not require grad (0 - xys, 4 - colors, 5 - opacities):
            # the kernel returns None for them
            extras = ctx.extras
            if not ctx.needs_input_grad[0]:
                extras |= EXTRAS_SKIP_V_XY
            if not ctx.needs_input_grad[4]:
                extras |= EXTRAS_SKIP_V_COLORS
            if not ctx.needs_input_grad[5]:
                extras |= EXTRAS_SKIP_V_OPACITY

            v_xy, v_xy_abs, v_conic, v_colors, v_opacity = rasterize_fn(
                img_height,
                img_width,
                ctx.block_width,
                ctx.num_images,
                ctx.num_intersects,
                gaussian_ids_grouped,
                tile_offsets,
                xys,
                conics,
                colors,
                opacities,
                final_idx,
                out_T,
                out_T_dx,
                out_T_dy,
                out_T_dxy,
                out_S_xy_cross,
                out_img,
                out_img_dx,
                out_img_dy,
                out_img_dxy,
                out_weights,
                v_out_img,
                v_out_img_dx,
                v_out_img_dy,
                v_out_img_dxy,
                v_out_T,
                v_out_T_dx,
                v_out_T_dy,
                v_out_T_dxy,
                extras,
                ctx.norm_eps,
            )

        xys.absgrad = v_xy_abs

        return (
            v_xy,  # xys
            None,  # extents
            v_conic,  # conics
            None,  # num_tiles_hit
            v_colors,  # colors
            v_opacity,  # opacities
            None,  # img_height
            None,  # img_width
            None,  # block_width
            None,  # num_images
            None,  # image_ids
            None,  # extras
            None,  # norm_eps
            None,  # norm_background
        )
