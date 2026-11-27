#include "cuda_runtime.h"
#include "forward.cuh"
#include <cstdio>
#include <iostream>
#include <math.h>
#include <torch/extension.h>
#include <tuple>
#include <c10/cuda/CUDAGuard.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x)                                                    \
    TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x)                                                         \
    CHECK_CUDA(x);                                                             \
    CHECK_CONTIGUOUS(x)
#define DEVICE_GUARD(_ten) \
    const at::cuda::OptionalCUDAGuard device_guard(device_of(_ten));

std::tuple<
    torch::Tensor, // output conics
    torch::Tensor> // output extent
compute_cov2d_bounds_tensor(
    const int num_pts,
    torch::Tensor &A,
    const c10::optional<torch::Tensor> &opacities);

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
project_gaussians_forward_tensor(
    const int num_points,
    torch::Tensor &cov2d,
    torch::Tensor &means2d,
    const c10::optional<torch::Tensor> &opacities,
    const unsigned img_height,
    const unsigned img_width,
    const unsigned block_width
);

std::tuple<
    torch::Tensor,
    torch::Tensor>
project_gaussians_backward_tensor(
    const int num_points,
    torch::Tensor &extent,
    torch::Tensor &conics,
    torch::Tensor &v_xy,
    torch::Tensor &v_conic
);

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
project_gaussians_forward_cholesky_tensor(
    const int num_points,
    torch::Tensor &cholesky,
    torch::Tensor &means2d,
    const c10::optional<torch::Tensor> &opacities,
    const unsigned img_height,
    const unsigned img_width,
    const unsigned block_width,
    unsigned extras = 0
);

std::tuple<torch::Tensor, torch::Tensor>
project_gaussians_backward_cholesky_tensor(
    const int num_points,
    torch::Tensor &extent,
    torch::Tensor &cholesky,
    torch::Tensor &conics,
    torch::Tensor &v_xy,
    torch::Tensor &v_conic,
    unsigned extras = 0
);

std::tuple<torch::Tensor, torch::Tensor> map_gaussian_to_intersects_tensor(
    const int num_points,
    const int num_intersects,
    const torch::Tensor &xys,
    const torch::Tensor &depths,
    const torch::Tensor &extent,
    const torch::Tensor &cum_tiles_hit,
    const std::tuple<int, int, int> tile_bounds,
    const unsigned block_width
);

torch::Tensor get_tile_bin_edges_tensor(
    int num_intersects,
    const torch::Tensor &isect_ids_sorted,
    const std::tuple<int, int, int> tile_bounds
);

std::tuple<int, torch::Tensor, torch::Tensor>
bin_and_group_gaussians_fused_tensor(
    const int num_points,
    const int num_images,
    const torch::Tensor &xys,
    const torch::Tensor &depths,
    const torch::Tensor &extents,
    const c10::optional<torch::Tensor> &image_ids,
    const std::tuple<int, int, int> tile_bounds,
    const unsigned block_width
);

std::tuple<
    torch::Tensor, // output img (RGB)
    torch::Tensor, // output img_dx (RGB)
    torch::Tensor, // output img_dy (RGB)
    torch::Tensor, // output img_dxy (RGB)
    torch::Tensor, // output T
    torch::Tensor, // output T_dx
    torch::Tensor, // output T_dy
    torch::Tensor, // output T_dxy
    torch::Tensor, // output S_xy_cross
    torch::Tensor, // output weights {W, W_dx, W_dy, W_dxy} (EXTRAS_NORMALIZE_WEIGHTS)
    torch::Tensor  // output final_idx
> rasterize_forward_tensor(
    const std::tuple<int, int, int> tile_bounds,
    const std::tuple<int, int, int> block,
    const std::tuple<int, int, int> img_size,
    const int num_images,
    const int num_intersects,
    const torch::Tensor &gaussian_ids_grouped,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &xys,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const c10::optional<torch::Tensor> &opacities,
    unsigned extras = 0,
    const float norm_eps = 0.f,
    const std::tuple<float, float, float> norm_background = std::make_tuple(0.f, 0.f, 0.f)
);

std::tuple<
    torch::Tensor, // output img
    torch::Tensor, // output T
    torch::Tensor  // output final_idx
> rasterize_forward_downscale_blend_tensor(
    const std::tuple<int, int, int> tile_bounds,
    const std::tuple<int, int, int> block,
    const std::tuple<int, int, int> img_size,
    const int num_images,
    const int num_intersects,
    const torch::Tensor &gaussian_ids_grouped,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &xys,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const c10::optional<torch::Tensor> &opacities
);

std::
    tuple<
        torch::Tensor, // dL_dxy
        torch::Tensor, // dL_dxy_abs
        torch::Tensor, // dL_dconic
        torch::Tensor, // dL_dcolors
        torch::Tensor  // dL_dopacities (optional, empty if opacities not provided)
        >
    rasterize_backward_tensor(
        const unsigned img_height,
        const unsigned img_width,
        const unsigned block_width,
        const int num_images,
        const int num_intersects,
        const torch::Tensor &gaussians_ids_grouped,
        const torch::Tensor &tile_offsets,
        const torch::Tensor &xys,
        const torch::Tensor &conics,
        const torch::Tensor &colors,
        const c10::optional<torch::Tensor> &opacities,
        const torch::Tensor &final_idx,
        const c10::optional<torch::Tensor> &out_T,
        const c10::optional<torch::Tensor> &out_T_dx,
        const c10::optional<torch::Tensor> &out_T_dy,
        const c10::optional<torch::Tensor> &out_T_dxy,
        const c10::optional<torch::Tensor> &out_S_xy_cross,
        const c10::optional<torch::Tensor> &out_img,
        const c10::optional<torch::Tensor> &out_img_dx,
        const c10::optional<torch::Tensor> &out_img_dy,
        const c10::optional<torch::Tensor> &out_img_dxy,
        const c10::optional<torch::Tensor> &out_weights,
        const torch::Tensor &v_out_img,
        const c10::optional<torch::Tensor> &v_out_img_dx,
        const c10::optional<torch::Tensor> &v_out_img_dy,
        const c10::optional<torch::Tensor> &v_out_img_dxy,
        const c10::optional<torch::Tensor> &v_out_T,
        const c10::optional<torch::Tensor> &v_out_T_dx,
        const c10::optional<torch::Tensor> &v_out_T_dy,
        const c10::optional<torch::Tensor> &v_out_T_dxy,
        unsigned extras,
        const float norm_eps
    );
