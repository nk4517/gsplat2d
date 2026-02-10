#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "floatN.cuh"

// compute the 2d gaussian parameters from 3d gaussian parameters
__global__ void project_gaussians_forward_kernel(
    const int num_points,
    const float3* __restrict__ cov2d,
    const float2* __restrict__ means2d,
    const float* __restrict__ opacities,
    const dim3 tile_bounds,
    const unsigned block_width,
    float2* __restrict__ xys,
    float2* __restrict__ extents,
    float3* __restrict__ conics,
    int32_t* __restrict__ num_tiles_hit
);


// project gaussians directly from cholesky decomposition
__global__ void project_gaussians_forward_kernel_cholesky(
    const int num_points,
    const float3* __restrict__ cholesky,  // [l11, l21, l22]
    const float2* __restrict__ means2d,
    const float* __restrict__ opacities,
    const dim3 tile_bounds,
    const unsigned block_width,
    bool for_downscale,
    float2* __restrict__ xys,
    float2* __restrict__ extents,
    float3* __restrict__ conics,
    int32_t* __restrict__ num_tiles_hit
);

__global__ void map_gaussian_to_intersects(
    const int num_points,
    const float2* __restrict__ xys,
    const float* __restrict__ depths,
    const float2* __restrict__ extents,
    const int32_t* __restrict__ cum_tiles_hit,
    const dim3 tile_bounds,
    const unsigned block_width,
    int64_t* __restrict__ isect_ids,
    int32_t* __restrict__ gaussian_ids
);

__global__ void get_tile_bin_edges(
    const int num_intersects, const int64_t* __restrict__ isect_ids_sorted, int2* __restrict__ tile_bins
);


__global__ void fused_map_and_count_kernel(
    const int num_points,
    const int num_images,
    const float2* __restrict__ xys,
    const float2* __restrict__ extents,
    const int32_t* __restrict__ image_ids,
    const dim3 tile_bounds,
    const unsigned block_width,
    int32_t* __restrict__ tile_counts
);

__global__ void fused_map_and_scatter_kernel(
    const int num_points,
    const int num_images,
    const float2* __restrict__ xys,
    const float* __restrict__ depths,
    const float2* __restrict__ extents,
    const int32_t* __restrict__ image_ids,
    const dim3 tile_bounds,
    const unsigned block_width,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ tile_counters,
    int32_t* __restrict__ gaussian_ids_out
);

// compute output color image from binned and sorted gaussians
template<bool WITH_UPSCALE_GRADS>
__global__ void rasterize_forward_unified(
    const uint32_t num_images,
    const uint32_t num_tiles_per_image,
    const uint32_t tile_size,
    const uint32_t n_isects,
    const dim3 tile_bounds,
    const dim3 img_size,
    const int32_t* __restrict__ gaussian_ids_grouped,
    const int32_t* __restrict__ tile_offsets,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float3* __restrict__ colors,
    const float* __restrict__ opacities,  // optional, can be nullptr
    int* __restrict__ final_index,
    float3* __restrict__ out_img,
    float* __restrict__ out_T,  // optional, nullptr if opacities is nullptr
    float3* __restrict__ out_img_dx,
    float3* __restrict__ out_img_dy,
    float3* __restrict__ out_img_dxy,
    float* __restrict__ out_T_dx,   // nullptr if opacities is nullptr
    float* __restrict__ out_T_dy,   // nullptr if opacities is nullptr
    float* __restrict__ out_T_dxy,  // nullptr if opacities is nullptr
    float* __restrict__ out_S_xy_cross  // nullptr if opacities is nullptr, needed for backward
);

__global__ void rasterize_forward_downscale_blend(
    const uint32_t num_images,
    const uint32_t num_tiles_per_image,
    const uint32_t tile_size,
    const uint32_t n_isects,
    const dim3 tile_bounds,
    const dim3 img_size,
    const int32_t* __restrict__ gaussian_ids_grouped,
    const int32_t* __restrict__ tile_offsets,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float3* __restrict__ colors,
    const float* __restrict__ opacities,
    int* __restrict__ final_index,
    float3* __restrict__ out_img,
    float* __restrict__ out_T
);
