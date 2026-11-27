#include "backward.cuh"
#include "bindings.h"
#include "forward.cuh"
#include "helpers.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <math.h>
#include <torch/extension.h>
#include <tuple>

namespace cg = cooperative_groups;

__global__ void compute_cov2d_bounds_kernel(
    const unsigned num_pts, const float* __restrict__ covs2d,
    const float* __restrict__ opacities, float* __restrict__ conics, float2* __restrict__ extents
) {
    unsigned row = cg::this_grid().thread_rank();
    if (row >= num_pts) {
        return;
    }
    int index = row * 3;
    float3 conic;
    float2 extent;
    float3 cov2d{
        (float)covs2d[index], (float)covs2d[index + 1], (float)covs2d[index + 2]
    };
    float opacity = opacities ? opacities[row] : 1.0f;
    compute_cov2d_bounds(cov2d, opacity, conic, extent);
    conics[index] = conic.x;
    conics[index + 1] = conic.y;
    conics[index + 2] = conic.z;
    extents[row] = extent;
}

std::tuple<
    torch::Tensor, // output conics
    torch::Tensor> // output extents
compute_cov2d_bounds_tensor(
    const int num_pts,
    torch::Tensor &covs2d,
    const c10::optional<torch::Tensor> &opacities) {
    DEVICE_GUARD(covs2d);
    CHECK_INPUT(covs2d);
    torch::Tensor conics = torch::zeros(
        {num_pts, covs2d.size(1)}, covs2d.options().dtype(torch::kFloat32)
    );
    torch::Tensor extents =
        torch::zeros({num_pts, 2}, covs2d.options().dtype(torch::kFloat32));

    int blocks = (num_pts + N_THREADS - 1) / N_THREADS;

    compute_cov2d_bounds_kernel<<<blocks, N_THREADS>>>(
        num_pts,
        covs2d.contiguous().data_ptr<float>(),
        opacities.has_value() ? opacities.value().contiguous().data_ptr<float>() : nullptr,
        conics.contiguous().data_ptr<float>(),
        (float2*)extents.contiguous().data_ptr<float>()
    );
    return std::make_tuple(conics, extents);
}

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
) {
    DEVICE_GUARD(cov2d);

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = int((img_width + block_width - 1) / block_width);
    tile_bounds_dim3.y = int((img_height + block_width - 1) / block_width);
    tile_bounds_dim3.z = 1;

    torch::Tensor xys_d =
        torch::zeros({num_points, 2}, cov2d.options().dtype(torch::kFloat32));

    torch::Tensor extents_d =
        torch::zeros({num_points, 2}, cov2d.options().dtype(torch::kFloat32));
    torch::Tensor conics_d =
        torch::zeros({num_points, 3}, cov2d.options().dtype(torch::kFloat32));
    torch::Tensor num_tiles_hit_d =
        torch::zeros({num_points}, cov2d.options().dtype(torch::kInt32));

    project_gaussians_forward_kernel<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points,
        (float3 *)cov2d.contiguous().data_ptr<float>(),
        (float2 *)means2d.contiguous().data_ptr<float>(),
        opacities.has_value() ? opacities.value().contiguous().data_ptr<float>() : nullptr,
        tile_bounds_dim3,
        block_width,
        (float2 *)xys_d.contiguous().data_ptr<float>(),
        (float2 *)extents_d.contiguous().data_ptr<float>(),
        (float3 *)conics_d.contiguous().data_ptr<float>(),
        num_tiles_hit_d.contiguous().data_ptr<int32_t>()
    );

    return std::make_tuple(
            xys_d, extents_d, conics_d, num_tiles_hit_d
    );
}

std::tuple<
    torch::Tensor,
    torch::Tensor>
project_gaussians_backward_tensor(
    const int num_points,
    torch::Tensor &extent,
    torch::Tensor &conics,
    torch::Tensor &v_xy,
    torch::Tensor &v_conic
){
    DEVICE_GUARD(conics);
    // Triangular covariance.
    torch::Tensor v_cov2d =
        torch::zeros({num_points, 3}, conics.options().dtype(torch::kFloat32));

    torch::Tensor v_mean2d =
        torch::zeros({num_points, 2}, conics.options().dtype(torch::kFloat32));

    project_gaussians_backward_kernel<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points,
        (float2 *)extent.contiguous().data_ptr<float>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float2 *)v_xy.contiguous().data_ptr<float>(),
        (float3 *)v_conic.contiguous().data_ptr<float>(),
        // Outputs.
        (float3 *)v_cov2d.contiguous().data_ptr<float>(),
        (float2 *)v_mean2d.contiguous().data_ptr<float>()
    );

    return std::make_tuple(v_cov2d, v_mean2d);
}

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
    unsigned extras
) {
    DEVICE_GUARD(cholesky);

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = int((img_width + block_width - 1) / block_width);
    tile_bounds_dim3.y = int((img_height + block_width - 1) / block_width);
    tile_bounds_dim3.z = 1;

    torch::Tensor xys_d =
        torch::zeros({num_points, 2}, cholesky.options().dtype(torch::kFloat32));

    torch::Tensor extent_d =
        torch::zeros({num_points, 2}, cholesky.options().dtype(torch::kFloat32));
    torch::Tensor conics_d =
        torch::zeros({num_points, 3}, cholesky.options().dtype(torch::kFloat32));
    torch::Tensor num_tiles_hit_d =
        torch::zeros({num_points}, cholesky.options().dtype(torch::kInt32));

    project_gaussians_forward_kernel_cholesky<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points,
        (float3 *)cholesky.contiguous().data_ptr<float>(),
        (float2 *)means2d.contiguous().data_ptr<float>(),
        opacities.has_value() ? opacities.value().contiguous().data_ptr<float>() : nullptr,
        tile_bounds_dim3,
        block_width,
        extras,
        (float2 *)xys_d.contiguous().data_ptr<float>(),
        (float2 *)extent_d.contiguous().data_ptr<float>(),
        (float3 *)conics_d.contiguous().data_ptr<float>(),
        num_tiles_hit_d.contiguous().data_ptr<int32_t>()
    );

    return std::make_tuple(
        xys_d, extent_d, conics_d, num_tiles_hit_d
    );
}

std::tuple<
    torch::Tensor,
    torch::Tensor>
project_gaussians_backward_cholesky_tensor(
    const int num_points,
    torch::Tensor &extent,
    torch::Tensor &cholesky,
    torch::Tensor &conics,
    torch::Tensor &v_xy,
    torch::Tensor &v_conic,
    unsigned extras
){
    DEVICE_GUARD(conics);

    torch::Tensor v_cholesky =
        torch::zeros({num_points, 3}, conics.options().dtype(torch::kFloat32));

    torch::Tensor v_mean2d =
        torch::zeros({num_points, 2}, conics.options().dtype(torch::kFloat32));

    project_gaussians_backward_kernel_cholesky<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points,
        (float2 *)extent.contiguous().data_ptr<float>(),
        (float3 *)cholesky.contiguous().data_ptr<float>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float2 *)v_xy.contiguous().data_ptr<float>(),
        (float3 *)v_conic.contiguous().data_ptr<float>(),
        extras,
        (float3 *)v_cholesky.contiguous().data_ptr<float>(),
        (float2 *)v_mean2d.contiguous().data_ptr<float>()
    );

    return std::make_tuple(v_cholesky, v_mean2d);
}

std::tuple<torch::Tensor, torch::Tensor> map_gaussian_to_intersects_tensor(
    const int num_points,
    const int num_intersects,
    const torch::Tensor &xys,
    const torch::Tensor &depths,
    const torch::Tensor &extent,
    const torch::Tensor &cum_tiles_hit,
    const std::tuple<int, int, int> tile_bounds,
    const unsigned block_width
) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(xys);
    CHECK_INPUT(depths);
    CHECK_INPUT(extent);
    CHECK_INPUT(cum_tiles_hit);

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = std::get<2>(tile_bounds);

    torch::Tensor gaussian_ids_unsorted =
        torch::zeros({num_intersects}, xys.options().dtype(torch::kInt32));
    torch::Tensor isect_ids_unsorted =
        torch::zeros({num_intersects}, xys.options().dtype(torch::kInt64));

    map_gaussian_to_intersects<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points,
        (float2 *)xys.contiguous().data_ptr<float>(),
        depths.contiguous().data_ptr<float>(),
        (float2 *)extent.contiguous().data_ptr<float>(),
        cum_tiles_hit.contiguous().data_ptr<int32_t>(),
        tile_bounds_dim3,
        block_width,
        // Outputs.
        isect_ids_unsorted.contiguous().data_ptr<int64_t>(),
        gaussian_ids_unsorted.contiguous().data_ptr<int32_t>()
    );

    return std::make_tuple(isect_ids_unsorted, gaussian_ids_unsorted);
}

torch::Tensor get_tile_bin_edges_tensor(
    int num_intersects, const torch::Tensor &isect_ids_sorted, 
    const std::tuple<int, int, int> tile_bounds
) {
    DEVICE_GUARD(isect_ids_sorted);
    CHECK_INPUT(isect_ids_sorted);
    int num_tiles = std::get<0>(tile_bounds) * std::get<1>(tile_bounds);
    torch::Tensor tile_bins = torch::zeros(
        {num_tiles, 2}, isect_ids_sorted.options().dtype(torch::kInt32)
    );
    get_tile_bin_edges<<<
        (num_intersects + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_intersects,
        isect_ids_sorted.contiguous().data_ptr<int64_t>(),
        (int2 *)tile_bins.contiguous().data_ptr<int>()
    );
    return tile_bins;
}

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
) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(xys);
    CHECK_INPUT(depths);
    CHECK_INPUT(extents);

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = std::get<2>(tile_bounds);

    int num_tiles_per_image = tile_bounds_dim3.x * tile_bounds_dim3.y;
    int total_tiles = num_images * num_tiles_per_image;
    auto opt = xys.options();

    // Pass 1: count intersections per tile
    torch::Tensor tile_counts = torch::zeros({total_tiles}, opt.dtype(torch::kInt32));
    fused_map_and_count_kernel<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points,
        num_images,
        (float2 *)xys.contiguous().data_ptr<float>(),
        (float2 *)extents.contiguous().data_ptr<float>(),
        image_ids.has_value() ? image_ids.value().contiguous().data_ptr<int32_t>() : nullptr,
        tile_bounds_dim3,
        block_width,
        tile_counts.data_ptr<int32_t>()
    );

    // Compute total intersects and offsets
    torch::Tensor cumsum = torch::cumsum(tile_counts, 0, torch::kInt32);
    int num_intersects = cumsum[-1].item<int>();
    
    torch::Tensor offsets = torch::zeros({total_tiles}, opt.dtype(torch::kInt32));
    if (total_tiles > 1) {
        offsets.slice(0, 1) = cumsum.slice(0, 0, -1);
    }

    // Pass 2: scatter gaussian_ids directly to grouped positions
    torch::Tensor tile_counters = torch::zeros({total_tiles}, opt.dtype(torch::kInt32));
    torch::Tensor gaussian_ids_grouped = torch::empty({num_intersects}, opt.dtype(torch::kInt32));

    if (num_intersects > 0) {
        fused_map_and_scatter_kernel<<<
            (num_points + N_THREADS - 1) / N_THREADS,
            N_THREADS>>>(
            num_points,
            num_images,
            (float2 *)xys.contiguous().data_ptr<float>(),
            depths.contiguous().data_ptr<float>(),
            (float2 *)extents.contiguous().data_ptr<float>(),
            image_ids.has_value() ? image_ids.value().contiguous().data_ptr<int32_t>() : nullptr,
            tile_bounds_dim3,
            block_width,
            offsets.data_ptr<int32_t>(),
            tile_counters.data_ptr<int32_t>(),
            gaussian_ids_grouped.data_ptr<int32_t>()
        );
    }

    return std::make_tuple(num_intersects, gaussian_ids_grouped, offsets);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
rasterize_forward_tensor(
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
    unsigned extras,
    const float norm_eps,
    const std::tuple<float, float, float> norm_background
) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(gaussian_ids_grouped);
    CHECK_INPUT(tile_offsets);
    CHECK_INPUT(xys);
    CHECK_INPUT(conics);
    CHECK_INPUT(colors);
    if (opacities.has_value()) {
        CHECK_INPUT(opacities.value());
    }

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = std::get<2>(tile_bounds);

    dim3 block_dim3;
    block_dim3.x = std::get<0>(block);
    block_dim3.y = std::get<1>(block);
    block_dim3.z = std::get<2>(block);

    dim3 img_size_dim3;
    img_size_dim3.x = std::get<0>(img_size);
    img_size_dim3.y = std::get<1>(img_size);
    img_size_dim3.z = std::get<2>(img_size);

    const int channels = colors.size(1);
    const int img_width = img_size_dim3.x;
    const int img_height = img_size_dim3.y;
    const int tile_width = tile_bounds_dim3.x;
    const int tile_height = tile_bounds_dim3.y;
    const int num_tiles = tile_width * tile_height;
    const int block_width = block_dim3.x;

    bool compute_upscale_grads = extras & EXTRAS_RASTERIZE_UPSCALE_GRADS;
    bool compute_T = extras & EXTRAS_RASTERIZE_T;
    bool normalize = extras & EXTRAS_NORMALIZE_WEIGHTS;
    TORCH_CHECK(!(normalize && compute_T), "EXTRAS_NORMALIZE_WEIGHTS can not be combined with EXTRAS_RASTERIZE_T");
    TORCH_CHECK(!normalize || norm_eps > 0.f, "EXTRAS_NORMALIZE_WEIGHTS requires norm_eps > 0");
    const float3 norm_background_f3 = make_float3(
        std::get<0>(norm_background), std::get<1>(norm_background), std::get<2>(norm_background)
    );

    torch::Tensor out_img = torch::zeros(
        {num_images, img_height, img_width, 3}, xys.options().dtype(torch::kFloat32)
    );
    torch::Tensor final_idx = torch::zeros(
        {num_images, img_height, img_width}, xys.options().dtype(torch::kInt32)
    );

    torch::Tensor out_T;
    if (compute_T) {
        out_T = torch::zeros(
            {num_images, img_height, img_width, 1}, xys.options().dtype(torch::kFloat32)
        );
    }

    torch::Tensor out_img_dx, out_img_dy, out_img_dxy;
    torch::Tensor out_T_dx, out_T_dy, out_T_dxy, out_S_xy_cross;

    if (compute_upscale_grads) {
        out_img_dx = torch::zeros(
            {num_images, img_height, img_width, 3}, xys.options().dtype(torch::kFloat32)
        );
        out_img_dy = torch::zeros(
            {num_images, img_height, img_width, 3}, xys.options().dtype(torch::kFloat32)
        );
        out_img_dxy = torch::zeros(
            {num_images, img_height, img_width, 3}, xys.options().dtype(torch::kFloat32)
        );
        if (compute_T) {
            out_T_dx = torch::zeros(
                {num_images, img_height, img_width, 1}, xys.options().dtype(torch::kFloat32)
            );
            out_T_dy = torch::zeros(
                {num_images, img_height, img_width, 1}, xys.options().dtype(torch::kFloat32)
            );
            out_T_dxy = torch::zeros(
                {num_images, img_height, img_width, 1}, xys.options().dtype(torch::kFloat32)
            );
            out_S_xy_cross = torch::zeros(
                {num_images, img_height, img_width, 1}, xys.options().dtype(torch::kFloat32)
            );
        }
    }

    // {W, W_dx, W_dy, W_dxy}, W = sum(alpha_i): consumed by the backward pass
    torch::Tensor out_weights;
    if (normalize) {
        out_weights = torch::zeros(
            {num_images, img_height, img_width, 4}, xys.options().dtype(torch::kFloat32)
        );
    }

    dim3 grid_dim3(num_images, tile_height, tile_width);

#define LAUNCH_RASTERIZE_FWD(WITH_T_VAL, WITH_UPSCALE_VAL, WITH_NORM_VAL) \
    rasterize_forward_unified<WITH_T_VAL, WITH_UPSCALE_VAL, WITH_NORM_VAL><<<grid_dim3, block_dim3>>>( \
        num_images, num_tiles, block_width, num_intersects, \
        tile_bounds_dim3, img_size_dim3, extras, norm_eps, norm_background_f3, \
        gaussian_ids_grouped.contiguous().data_ptr<int32_t>(), \
        tile_offsets.contiguous().data_ptr<int32_t>(), \
        (float2 *)xys.contiguous().data_ptr<float>(), \
        (float3 *)conics.contiguous().data_ptr<float>(), \
        (float3 *)colors.contiguous().data_ptr<float>(), \
        opacities.has_value() ? opacities.value().contiguous().data_ptr<float>() : nullptr, \
        final_idx.contiguous().data_ptr<int>(), \
        (float3 *)out_img.contiguous().data_ptr<float>(), \
        out_img_dx.defined() ? (float3 *)out_img_dx.contiguous().data_ptr<float>() : nullptr, \
        out_img_dy.defined() ? (float3 *)out_img_dy.contiguous().data_ptr<float>() : nullptr, \
        out_img_dxy.defined() ? (float3 *)out_img_dxy.contiguous().data_ptr<float>() : nullptr, \
        out_T.defined() ? out_T.contiguous().data_ptr<float>() : nullptr, \
        out_T_dx.defined() ? out_T_dx.contiguous().data_ptr<float>() : nullptr, \
        out_T_dy.defined() ? out_T_dy.contiguous().data_ptr<float>() : nullptr, \
        out_T_dxy.defined() ? out_T_dxy.contiguous().data_ptr<float>() : nullptr, \
        out_S_xy_cross.defined() ? out_S_xy_cross.contiguous().data_ptr<float>() : nullptr, \
        out_weights.defined() ? (float4 *)out_weights.contiguous().data_ptr<float>() : nullptr \
    )

    if (normalize && compute_upscale_grads) {
        LAUNCH_RASTERIZE_FWD(false, true, true);
    } else if (normalize) {
        LAUNCH_RASTERIZE_FWD(false, false, true);
    } else if (compute_T && compute_upscale_grads) {
        LAUNCH_RASTERIZE_FWD(true, true, false);
    } else if (compute_T) {
        LAUNCH_RASTERIZE_FWD(true, false, false);
    } else if (compute_upscale_grads) {
        LAUNCH_RASTERIZE_FWD(false, true, false);
    } else {
        LAUNCH_RASTERIZE_FWD(false, false, false);
    }
#undef LAUNCH_RASTERIZE_FWD

    return std::make_tuple(out_img, out_img_dx, out_img_dy, out_img_dxy, out_T, out_T_dx, out_T_dy, out_T_dxy, out_S_xy_cross, out_weights, final_idx);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
rasterize_forward_downscale_blend_tensor(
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
) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(gaussian_ids_grouped);
    CHECK_INPUT(tile_offsets);
    CHECK_INPUT(xys);
    CHECK_INPUT(conics);
    CHECK_INPUT(colors);
    if (opacities.has_value()) {
        CHECK_INPUT(opacities.value());
    }

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = std::get<2>(tile_bounds);

    dim3 block_dim3;
    block_dim3.x = std::get<0>(block);
    block_dim3.y = std::get<1>(block);
    block_dim3.z = std::get<2>(block);

    dim3 img_size_dim3;
    img_size_dim3.x = std::get<0>(img_size);
    img_size_dim3.y = std::get<1>(img_size);
    img_size_dim3.z = std::get<2>(img_size);

    const int channels = colors.size(1);
    const int img_width = img_size_dim3.x;
    const int img_height = img_size_dim3.y;
    const int tile_width = tile_bounds_dim3.x;
    const int tile_height = tile_bounds_dim3.y;
    const int num_tiles = tile_width * tile_height;
    const int block_width = block_dim3.x;

    bool have_opacities = opacities.has_value();

    torch::Tensor out_img = torch::zeros(
        {num_images, img_height, img_width, channels}, xys.options().dtype(torch::kFloat32)
    );
    torch::Tensor out_T;
    if (have_opacities) {
        out_T = torch::zeros(
            {num_images, img_height, img_width, 1}, xys.options().dtype(torch::kFloat32)
        );
    }
    torch::Tensor final_idx = torch::zeros(
        {num_images, img_height, img_width}, xys.options().dtype(torch::kInt32)
    );

    dim3 grid_dim3(num_images, tile_height, tile_width);
    rasterize_forward_downscale_blend<<<grid_dim3, block_dim3>>>(
        num_images,
        num_tiles,
        block_width,
        num_intersects,
        tile_bounds_dim3,
        img_size_dim3,
        gaussian_ids_grouped.contiguous().data_ptr<int32_t>(),
        tile_offsets.contiguous().data_ptr<int32_t>(),
        (float2 *)xys.contiguous().data_ptr<float>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float3 *)colors.contiguous().data_ptr<float>(),
        have_opacities ? opacities.value().contiguous().data_ptr<float>() : nullptr,
        final_idx.contiguous().data_ptr<int>(),
        (float3 *)out_img.contiguous().data_ptr<float>(),
        have_opacities ? out_T.contiguous().data_ptr<float>() : nullptr
    );

    return std::make_tuple(out_img, out_T, final_idx);
}

std::
    tuple<
        torch::Tensor, // dL_dxy
        torch::Tensor, // dL_dxy_abs
        torch::Tensor, // dL_dconic
        torch::Tensor, // dL_dcolors
        torch::Tensor  // dL_dopacities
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
    ) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(xys);
    CHECK_INPUT(colors);
    if (opacities.has_value()) {
        CHECK_INPUT(opacities.value());
    }

    if (xys.ndimension() != 2 || xys.size(1) != 2) {
        AT_ERROR("xys must have dimensions (num_points, 2)");
    }

    if (colors.ndimension() != 2 || colors.size(1) != 3) {
        AT_ERROR("colors must have 2 dimensions");
    }

    const int num_points = xys.size(0);
    const dim3 tile_bounds = {
        (img_width + block_width - 1) / block_width,
        (img_height + block_width - 1) / block_width,
        1
    };
    const int tile_width = tile_bounds.x;
    const int tile_height = tile_bounds.y;
    const int num_tiles = tile_width * tile_height;
    const dim3 block_dim(block_width, block_width, 1);
    const dim3 img_size = {img_width, img_height, 1};
    const int channels = colors.size(1);

    // EXTRAS_SKIP_V_*: gradient not requested by autograd -> tensor stays undefined (None in python), kernel gets nullptr
    torch::Tensor v_xy = (extras & EXTRAS_SKIP_V_XY)
        ? torch::Tensor()
        : torch::zeros({num_points, 2}, xys.options());
    torch::Tensor v_xy_abs = (extras & EXTRAS_RASTERIZE_XY_ABS)
        ? torch::zeros({num_points, 2}, xys.options())
        : torch::Tensor();
    torch::Tensor v_conic = torch::zeros({num_points, 3}, xys.options());
    torch::Tensor v_colors = (extras & EXTRAS_SKIP_V_COLORS)
        ? torch::Tensor()
        : torch::zeros({num_points, channels}, xys.options());
    torch::Tensor v_opacity = (opacities.has_value() && !(extras & EXTRAS_SKIP_V_OPACITY))
        ? torch::zeros({num_points}, xys.options())
        : torch::Tensor();

    bool compute_T = extras & EXTRAS_RASTERIZE_T;
    bool compute_upscale = v_out_img_dx.has_value();
    bool normalize = extras & EXTRAS_NORMALIZE_WEIGHTS;
    TORCH_CHECK(!(normalize && compute_T), "EXTRAS_NORMALIZE_WEIGHTS can not be combined with EXTRAS_RASTERIZE_T");
    TORCH_CHECK(!normalize || (out_img.has_value() && out_weights.has_value()),
                "EXTRAS_NORMALIZE_WEIGHTS backward requires forward out_img and out_weights");
    TORCH_CHECK(!(normalize && compute_upscale) || (out_img_dx.has_value() && out_img_dy.has_value() && out_img_dxy.has_value()),
                "EXTRAS_NORMALIZE_WEIGHTS backward with upscale grads requires forward out_img_dx / dy / dxy");

#define LAUNCH_RASTERIZE_BWD_KERNEL(KERNEL, WITH_T_VAL, WITH_UPSCALE_VAL, WITH_NORM_VAL) \
    KERNEL<WITH_T_VAL, WITH_UPSCALE_VAL, WITH_NORM_VAL><<<grid_dim, block_dim>>>( \
        num_images, num_tiles, block_width, num_intersects, \
        tile_bounds, img_size, extras, norm_eps, \
        gaussians_ids_grouped.contiguous().data_ptr<int>(), \
        tile_offsets.contiguous().data_ptr<int32_t>(), \
        (float2 *)xys.contiguous().data_ptr<float>(), \
        (float3 *)conics.contiguous().data_ptr<float>(), \
        (float3 *)colors.contiguous().data_ptr<float>(), \
        opacities.has_value() ? opacities.value().contiguous().data_ptr<float>() : nullptr, \
        final_idx.contiguous().data_ptr<int>(), \
        out_T.has_value() ? out_T.value().contiguous().data_ptr<float>() : nullptr, \
        out_T_dx.has_value() ? out_T_dx.value().contiguous().data_ptr<float>() : nullptr, \
        out_T_dy.has_value() ? out_T_dy.value().contiguous().data_ptr<float>() : nullptr, \
        out_T_dxy.has_value() ? out_T_dxy.value().contiguous().data_ptr<float>() : nullptr, \
        out_S_xy_cross.has_value() ? out_S_xy_cross.value().contiguous().data_ptr<float>() : nullptr, \
        out_img.has_value() ? (float3 *)out_img.value().contiguous().data_ptr<float>() : nullptr, \
        out_img_dx.has_value() ? (float3 *)out_img_dx.value().contiguous().data_ptr<float>() : nullptr, \
        out_img_dy.has_value() ? (float3 *)out_img_dy.value().contiguous().data_ptr<float>() : nullptr, \
        out_img_dxy.has_value() ? (float3 *)out_img_dxy.value().contiguous().data_ptr<float>() : nullptr, \
        out_weights.has_value() ? (float4 *)out_weights.value().contiguous().data_ptr<float>() : nullptr, \
        (float3 *)v_out_img.contiguous().data_ptr<float>(), \
        v_out_img_dx.has_value() ? (float3 *)v_out_img_dx.value().contiguous().data_ptr<float>() : nullptr, \
        v_out_img_dy.has_value() ? (float3 *)v_out_img_dy.value().contiguous().data_ptr<float>() : nullptr, \
        v_out_img_dxy.has_value() ? (float3 *)v_out_img_dxy.value().contiguous().data_ptr<float>() : nullptr, \
        v_out_T.has_value() ? v_out_T.value().contiguous().data_ptr<float>() : nullptr, \
        v_out_T_dx.has_value() ? v_out_T_dx.value().contiguous().data_ptr<float>() : nullptr, \
        v_out_T_dy.has_value() ? v_out_T_dy.value().contiguous().data_ptr<float>() : nullptr, \
        v_out_T_dxy.has_value() ? v_out_T_dxy.value().contiguous().data_ptr<float>() : nullptr, \
        v_xy.defined() ? (float2 *)v_xy.contiguous().data_ptr<float>() : nullptr, \
        v_xy_abs.defined() ? (float2 *)v_xy_abs.contiguous().data_ptr<float>() : nullptr, \
        (float3 *)v_conic.contiguous().data_ptr<float>(), \
        v_colors.defined() ? (float3 *)v_colors.contiguous().data_ptr<float>() : nullptr, \
        v_opacity.defined() ? v_opacity.contiguous().data_ptr<float>() : nullptr \
    )

#define LAUNCH_RASTERIZE_BWD(WITH_T_VAL, WITH_UPSCALE_VAL, WITH_NORM_VAL) \
    if (USE_PER_SPLAT_RASTERIZE_BACKWARD) { \
        LAUNCH_RASTERIZE_BWD_KERNEL(rasterize_backward_per_splat_kernel, WITH_T_VAL, WITH_UPSCALE_VAL, WITH_NORM_VAL); \
    } else { \
        LAUNCH_RASTERIZE_BWD_KERNEL(rasterize_backward_kernel_unified, WITH_T_VAL, WITH_UPSCALE_VAL, WITH_NORM_VAL); \
    }

    dim3 grid_dim(num_images, tile_height, tile_width);
    if (normalize && compute_upscale) {
        LAUNCH_RASTERIZE_BWD(false, true, true);
    } else if (normalize) {
        LAUNCH_RASTERIZE_BWD(false, false, true);
    } else if (compute_T && compute_upscale) {
        LAUNCH_RASTERIZE_BWD(true, true, false);
    } else if (compute_T) {
        LAUNCH_RASTERIZE_BWD(true, false, false);
    } else if (compute_upscale) {
        LAUNCH_RASTERIZE_BWD(false, true, false);
    } else {
        LAUNCH_RASTERIZE_BWD(false, false, false);
    }
#undef LAUNCH_RASTERIZE_BWD
#undef LAUNCH_RASTERIZE_BWD_KERNEL

    return std::make_tuple(v_xy, v_xy_abs, v_conic, v_colors, v_opacity);
}

