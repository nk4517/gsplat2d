#include "forward.cuh"
#include "helpers.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <iostream>
#include <cuda_fp16.h>

namespace cg = cooperative_groups;

// kernel function for projecting each gaussian on device
// each thread processes one gaussian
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
) {
    unsigned idx = cg::this_grid().thread_rank(); // idx of thread within grid
    if (idx >= num_points) {
        return;
    }
    extents[idx] = {0.f, 0.f};
    num_tiles_hit[idx] = 0;

    float3 conic;
    float2 extent;
    float3 cov2d_f = cov2d[idx];
    float opacity = opacities ? opacities[idx] : 1.0f;
    bool ok = compute_cov2d_bounds(cov2d_f, opacity, conic, extent);
    if (!ok)
        return; // zero determinant

    conics[idx] = conic;

    float2 center = means2d[idx];
    uint2 tile_min, tile_max;
    get_tile_bbox(center, extent, tile_bounds, tile_min, tile_max, block_width);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) {
        return;
    }

    num_tiles_hit[idx] = tile_area;
    extents[idx] = extent;
    xys[idx] = center;
}

__global__ void project_gaussians_forward_kernel_cholesky(
    const int num_points,
    const float3* __restrict__ cholesky,  // [l11, l21, l22]
    const float2* __restrict__ means2d,
    const float* __restrict__ opacities,
    const dim3 tile_bounds,
    const unsigned block_width,
    unsigned extras,
    float2* __restrict__ xys,
    float2* __restrict__ extent_out,
    float3* __restrict__ conics,
    int32_t* __restrict__ num_tiles_hit
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_points) {
        return;
    }
    extent_out[idx] = {0.f, 0.f};
    num_tiles_hit[idx] = 0;

    // cholesky -> cov2d conversion
    float3 chol = cholesky[idx];
    const bool raw_cholesky = extras & EXTRAS_SOFTPLUS_CHOLESKY_DIAG;
    const bool for_downscale = extras & EXTRAS_FOR_DOWNSCALE;
    float l11 = raw_cholesky ? log1pf(__expf(chol.x)) : chol.x;
    float l21 = chol.y;
    float l22 = raw_cholesky ? log1pf(__expf(chol.z)) : chol.z;
    float3 cov2d_f = {
        l11 * l11,           // a = l11^2
        l11 * l21,           // b = l11 * l21
        l21 * l21 + l22 * l22  // c = l21^2 + l22^2
    };

    float3 conic;
    float2 extent;
    float opacity = opacities ? opacities[idx] : 1.0f;
    if ((extras & EXTRAS_SIGMOID_COLORS_OPACITIES) && opacities) {
        opacity = 1.f / (1.f + __expf(-opacity));
    }
    bool ok = compute_cov2d_bounds(cov2d_f, opacity, conic, extent, for_downscale);
    if (!ok)
        return;

    conics[idx] = conic;

    float2 center = means2d[idx];
    uint2 tile_min, tile_max;
    get_tile_bbox(center, extent, tile_bounds, tile_min, tile_max, block_width);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) {
        return;
    }

    num_tiles_hit[idx] = tile_area;
    extent_out[idx] = extent;
    xys[idx] = center;
}

// kernel to map each intersection from tile ID and depth to a gaussian
// writes output to isect_ids and gaussian_ids
__global__ void map_gaussian_to_intersects(
    const int num_points,
    const float2* __restrict__ xys,
    const float* __restrict__ depths,
    const float2* __restrict__ extent,
    const int32_t* __restrict__ cum_tiles_hit,
    const dim3 tile_bounds,
    const unsigned block_width,
    int64_t* __restrict__ isect_ids,
    int32_t* __restrict__ gaussian_ids
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_points)
        return;
    if (extent[idx].x <= 0.f || extent[idx].y <= 0.f)
        return;
    // get the tile bbox for gaussian
    uint2 tile_min, tile_max;
    float2 center = xys[idx];
    get_tile_bbox(center, extent[idx], tile_bounds, tile_min, tile_max, block_width);

    // update the intersection info for all tiles this gaussian hits
    int32_t cur_idx = (idx == 0) ? 0 : cum_tiles_hit[idx - 1];
    // printf("point %d starting at %d\n", idx, cur_idx);
    int64_t depth_id = (int64_t) * (int32_t *)&(depths[idx]);
    for (int i = tile_min.y; i < tile_max.y; ++i) {
        for (int j = tile_min.x; j < tile_max.x; ++j) {
            // isect_id is tile ID and depth as int32
            int64_t tile_id = i * tile_bounds.x + j; // tile within image
            isect_ids[cur_idx] = (tile_id << 32) | depth_id; // tile | depth id
            gaussian_ids[cur_idx] = idx;                     // 3D gaussian id
            ++cur_idx; // handles gaussians that hit more than one tile
        }
    }
}

// kernel to map sorted intersection IDs to tile bins
// expect that intersection IDs are sorted by increasing tile ID
// i.e. intersections of a tile are in contiguous chunks
__global__ void get_tile_bin_edges(
    const int num_intersects, const int64_t* __restrict__ isect_ids_sorted, int2* __restrict__ tile_bins
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_intersects)
        return;
    // save the indices where the tile_id changes
    int32_t cur_tile_idx = (int32_t)(isect_ids_sorted[idx] >> 32);
    if (idx == 0 || idx == num_intersects - 1) {
        if (idx == 0)
            tile_bins[cur_tile_idx].x = 0;
        if (idx == num_intersects - 1)
            tile_bins[cur_tile_idx].y = num_intersects;
    }
    if (idx == 0)
        return;
    int32_t prev_tile_idx = (int32_t)(isect_ids_sorted[idx - 1] >> 32);
    if (prev_tile_idx != cur_tile_idx) {
        tile_bins[prev_tile_idx].y = idx;
        tile_bins[cur_tile_idx].x = idx;
        return;
    }
}

// Fused kernel: iterate over gaussians, count intersections per tile
__global__ void fused_map_and_count_kernel(
    const int num_points,
    const int num_images,
    const float2* __restrict__ xys,
    const float2* __restrict__ extents,
    const int32_t* __restrict__ image_ids,
    const dim3 tile_bounds,
    const unsigned block_width,
    int32_t* __restrict__ tile_counts
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_points)
        return;
    if (extents[idx].x <= 0.f || extents[idx].y <= 0.f)
        return;

    const int32_t num_tiles_per_image = tile_bounds.x * tile_bounds.y;
    const int32_t image_id = image_ids ? image_ids[idx] : 0;
    const int32_t tile_offset = image_id * num_tiles_per_image;

    float2 center = xys[idx];
    uint2 tile_min, tile_max;
    get_tile_bbox(center, extents[idx], tile_bounds, tile_min, tile_max, block_width);

    for (int i = tile_min.y; i < tile_max.y; ++i) {
        for (int j = tile_min.x; j < tile_max.x; ++j) {
            int32_t tile_id = tile_offset + i * tile_bounds.x + j;
            atomicAdd(&tile_counts[tile_id], 1);
        }
    }
}

// Fused kernel: iterate over gaussians, scatter directly to grouped buffers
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
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_points)
        return;
    if (extents[idx].x <= 0.f || extents[idx].y <= 0.f)
        return;

    const int32_t num_tiles_per_image = tile_bounds.x * tile_bounds.y;
    const int32_t image_id = image_ids ? image_ids[idx] : 0;
    const int32_t tile_offset = image_id * num_tiles_per_image;

    float2 center = xys[idx];
    uint2 tile_min, tile_max;
    get_tile_bbox(center, extents[idx], tile_bounds, tile_min, tile_max, block_width);

    for (int i = tile_min.y; i < tile_max.y; ++i) {
        for (int j = tile_min.x; j < tile_max.x; ++j) {
            int32_t tile_id = tile_offset + i * tile_bounds.x + j;
            int32_t pos = offsets[tile_id] + atomicAdd(&tile_counters[tile_id], 1);
            gaussian_ids_out[pos] = idx;
        }
    }
}

// Kernel for computing tile bin edges from tile_counts and offsets
__global__ void compute_tile_bins_kernel(
    const int num_tiles,
    const int32_t* __restrict__ tile_counts,
    const int32_t* __restrict__ offsets,
    int2* __restrict__ tile_bins
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_tiles)
        return;

    int32_t start = offsets[idx];
    int32_t count = tile_counts[idx];
    tile_bins[idx] = {start, start + count};
}

template<bool WITH_T, bool WITH_UPSCALE_GRADS, bool WITH_NORM>
__global__ void rasterize_forward_unified(
    const uint32_t num_images,
    const uint32_t num_tiles_per_image,
    const uint32_t tile_size,
    const uint32_t n_isects,
    const dim3 tile_bounds,
    const dim3 img_size,
    const unsigned extras,
    const float norm_eps,
    const float3 norm_background,
    const int32_t* __restrict__ gaussian_ids_grouped,
    const int32_t* __restrict__ tile_offsets,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float3* __restrict__ colors,
    const float* __restrict__ opacities,
    int* __restrict__ final_index,
    float3* __restrict__ out_img,
    float3* __restrict__ out_img_dx,
    float3* __restrict__ out_img_dy,
    float3* __restrict__ out_img_dxy,
    float* __restrict__ out_T,
    float* __restrict__ out_T_dx,
    float* __restrict__ out_T_dy,
    float* __restrict__ out_T_dxy,
    float* __restrict__ out_S_xy_cross,
    float4* __restrict__ out_weights
) {
    auto block = cg::this_thread_block();
    uint32_t image_id = block.group_index().x;
    int32_t tile_id = block.group_index().y * tile_bounds.x + block.group_index().z;
    unsigned i =
        block.group_index().y * tile_size + block.thread_index().y;
    unsigned j =
        block.group_index().z * tile_size + block.thread_index().x;

    // Offset per-image buffers
    const uint32_t pixels_per_image = img_size.x * img_size.y;
    tile_offsets += image_id * num_tiles_per_image;
    out_img += image_id * pixels_per_image;
    final_index += image_id * pixels_per_image;
    if constexpr (WITH_T) {
        out_T += image_id * pixels_per_image;
    }
    if constexpr (WITH_UPSCALE_GRADS) {
        out_img_dx += image_id * pixels_per_image;
        out_img_dy += image_id * pixels_per_image;
        out_img_dxy += image_id * pixels_per_image;
        if constexpr (WITH_T) {
            out_T_dx += image_id * pixels_per_image;
            out_T_dy += image_id * pixels_per_image;
            out_T_dxy += image_id * pixels_per_image;
            out_S_xy_cross += image_id * pixels_per_image;
        }
    }
    if constexpr (WITH_NORM) {
        out_weights += image_id * pixels_per_image;
    }

    float px = (float)j + 0.5;
    float py = (float)i + 0.5;
    int32_t pix_id = i * img_size.x + j;

    bool inside = (i < img_size.y && j < img_size.x);
    bool done = !inside;
    // keep not rasterizing threads around for reading data

    // which gaussians to look through in this tile (prefix sum format)
    const int32_t range_start = tile_offsets[tile_id];
    const bool is_last_tile = (image_id == num_images - 1) && (tile_id == (int32_t)num_tiles_per_image - 1);
    const int32_t range_end = is_last_tile ? n_isects : tile_offsets[tile_id + 1];
    const int2 range = {range_start, range_end};

    const int block_size = block.size();
    int num_batches = (range.y - range.x + block_size - 1) / block_size;

    __shared__ int32_t id_batch[MAX_BLOCK_SIZE];
    __shared__ float2 xy_batch[MAX_BLOCK_SIZE];
    __shared__ float3 conic_batch[MAX_BLOCK_SIZE];
    __shared__ float opacity_batch[MAX_BLOCK_SIZE];
    __shared__ float log_alpha_thresh_batch[MAX_BLOCK_SIZE];
    __shared__ float3 colors_batch[MAX_BLOCK_SIZE];

    int cur_idx = 0;
    int tr = block.thread_rank();
    float3 pix_out = {0.f, 0.f, 0.f};
    float pix_T = 1.f;   // T = product of (1 - alpha)
    float3 pix_dx = {0.f, 0.f, 0.f};
    float3 pix_dy = {0.f, 0.f, 0.f};
    float3 pix_dxy = {0.f, 0.f, 0.f};
    float pix_S_x = 0.f, pix_S_y = 0.f, pix_S_xy = 0.f;
    float pix_S_xy_cross = 0.f;
    // WITH_NORM: W = sum(alpha_i) and its pixel derivatives
    float pix_W = 0.f, pix_W_dx = 0.f, pix_W_dy = 0.f, pix_W_dxy = 0.f;

    // each thread loads one gaussian at a time before rasterizing its designated pixel
    for (int b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(done) >= block_size) {
            break;  // end early if entire tile is done
        }

        int batch_start = range.x + block_size * b;
        int idx = batch_start + tr;
        if (idx < range.y) {
            // each thread fetch 1 gaussian from front to back
            int32_t g_id = gaussian_ids_grouped[idx];
            id_batch[tr] = g_id;
            xy_batch[tr] = xys[g_id];
            conic_batch[tr] = conics[g_id];
            float o = opacities ? opacities[g_id] : 1.0f;
            float3 c = colors[g_id];
            if (extras & EXTRAS_SIGMOID_COLORS_OPACITIES) {
                if (opacities) {
                    o = 1.f / (1.f + __expf(-o));
                }
                c.x = 1.f / (1.f + __expf(-c.x));
                c.y = 1.f / (1.f + __expf(-c.y));
                c.z = 1.f / (1.f + __expf(-c.z));
            }
            opacity_batch[tr] = o;
            // arXiv:2506.02774 4.2 Preemptive α-Filtering
            // opacity * exp(-sigma) >= ALPHA_THRESHOLD
            // -> sigma <= log(opacity / ALPHA_THRESHOLD) = log_alpha_thresh
            log_alpha_thresh_batch[tr] = logf(SNUGBOX_ALPHA_INV * o);
            colors_batch[tr] = c;
        }

        // wait for other threads to collect the gaussians in batch
        block.sync();

        // process gaussians in the current batch for this pixel
        int batch_size = min(block_size, range.y - batch_start);
        for (int t = 0; (t < batch_size) && inside; ++t) {
            const float3 conic = conic_batch[t];
            const float2 xy = xy_batch[t];
            // d = μ - p (classical 3DGS convention: center - pixel)
            const float2 d = {xy.x - px, xy.y - py};
            const float sigma = 0.5f * (conic.x * d.x * d.x +
                                        conic.z * d.y * d.y) +
                                conic.y * d.x * d.y;
            if (sigma < 0.f || sigma > log_alpha_thresh_batch[t]) {
                continue;
            }
            const float opacity = opacity_batch[t];
            const float alpha = min(0.999f, opacity * __expf(-sigma));

            const float3 c = colors_batch[t];
            pix_out += c * alpha;
            pix_T *= (1.f - alpha);
            if constexpr (WITH_NORM) {
                pix_W += alpha;
            }

            if constexpr (WITH_UPSCALE_GRADS) {
                // g_x, g_y = gradient of sigma w.r.t. d (not pixel!)
                // g_x = ∂σ/∂d_x = a*d_x + b*d_y
                // g_y = ∂σ/∂d_y = b*d_x + c*d_y
                const float g_x = conic.x * d.x + conic.y * d.y;
                const float g_y = conic.y * d.x + conic.z * d.y;

                // Since d = μ - p, we have ∂d/∂p = -1, so:
                // σ_x = ∂σ/∂p_x = g_x * (-1) = -g_x
                // σ_y = ∂σ/∂p_y = g_y * (-1) = -g_y
                // α_x = -α * σ_x = α * g_x
                // α_y = -α * σ_y = α * g_y
                const float d_alpha_dx = alpha * g_x;
                const float d_alpha_dy = alpha * g_y;

                // α_xy = α * (g_x * g_y - b), where b = conic.y
                const float d2_alpha_dxdy = alpha * (g_x * g_y - conic.y);

                // Accumulate gradients for weighted summation (simplified from Eqs. 46-49)
                // For weighted sum: I(x,y) = Σ c_i * α_i(x,y)
                // ∂I/∂x = Σ c_i * ∂α_i/∂x (no alpha-compositing terms)
                pix_dx += c * d_alpha_dx;
                // ∂I/∂y = Σ c_i * ∂α_i/∂y
                pix_dy += c * d_alpha_dy;
                // ∂²I/∂x∂y = Σ c_i * ∂²α_i/∂x∂y
                pix_dxy += c * d2_alpha_dxdy;
                if constexpr (WITH_NORM) {
                    pix_W_dx += d_alpha_dx;
                    pix_W_dy += d_alpha_dy;
                    pix_W_dxy += d2_alpha_dxdy;
                }

                // ============================================================
                // T derivatives for alpha-mask upscaling
                // ============================================================
                // T = Π(1-α_i)
                // dT/dx = -T * S_x,  where S_x = Σ(dα_i/dx / (1-α_i))
                // dT/dy = -T * S_y,  where S_y = Σ(dα_i/dy / (1-α_i))
                //
                // For d2T/dxdy, applying product rule to dT/dx = -T * S_x:
                //   d2T/dxdy = -dT/dy * S_x - T * dS_x/dy
                //            = T * S_x * S_y - T * dS_x/dy
                //
                // dS_x/dy = Σ d/dy(dα/dx / (1-α))
                //         = Σ [d2α/dxdy/(1-α) + (dα/dx * dα/dy)/(1-α)²]
                //         = S_xy + S_xy_cross
                //
                // Therefore: d2T/dxdy = T * (S_x * S_y - S_xy - S_xy_cross)
                //
                // S_xy_cross is needed for correct backward pass when training
                // alpha masks with upscale gradients. Without it, backward
                // cannot recover S_xy from stored T derivatives.
                //
                // Without upscaled alpha loss, v_T_dxy = 0 and S_xy_cross
                // has no effect on gradients.
                if constexpr (WITH_T) {
                    float one_minus_alpha = 1.f - alpha;
                    pix_S_x += d_alpha_dx / one_minus_alpha;
                    pix_S_y += d_alpha_dy / one_minus_alpha;
                    pix_S_xy += d2_alpha_dxdy / one_minus_alpha;
                    pix_S_xy_cross += (d_alpha_dx * d_alpha_dy) / (one_minus_alpha * one_minus_alpha);
                }
            }

            cur_idx = batch_start + t;
        }
    }

    if (inside) {
        final_index[pix_id] = cur_idx;
        if constexpr (WITH_NORM) {
            // N = (I + eps * bg) / D, D = W + eps; quotient rule for the pixel derivatives
            // (eps and bg are constants: they enter the derivatives only through N and D)
            const float inv_D = 1.f / (pix_W + norm_eps);
            pix_out = (pix_out + norm_background * norm_eps) * inv_D;
            if constexpr (WITH_UPSCALE_GRADS) {
                pix_dx = (pix_dx - pix_out * pix_W_dx) * inv_D;
                pix_dy = (pix_dy - pix_out * pix_W_dy) * inv_D;
                pix_dxy = (pix_dxy - pix_dx * pix_W_dy - pix_dy * pix_W_dx - pix_out * pix_W_dxy) * inv_D;
            }
            out_weights[pix_id] = make_float4(pix_W, pix_W_dx, pix_W_dy, pix_W_dxy);
        }
        out_img[pix_id] = pix_out;
        if constexpr (WITH_T) {
            out_T[pix_id] = pix_T;
        }
        if constexpr (WITH_UPSCALE_GRADS) {
            out_img_dx[pix_id] = pix_dx;
            out_img_dy[pix_id] = pix_dy;
            out_img_dxy[pix_id] = pix_dxy;
            if constexpr (WITH_T) {
                float T_dx = -pix_T * pix_S_x;
                float T_dy = -pix_T * pix_S_y;
                float T_dxy = pix_T * (pix_S_x * pix_S_y - pix_S_xy - pix_S_xy_cross);
                out_T_dx[pix_id] = T_dx;
                out_T_dy[pix_id] = T_dy;
                out_T_dxy[pix_id] = T_dxy;
                out_S_xy_cross[pix_id] = pix_S_xy_cross;
            }
        }
    }
}

#define INSTANTIATE_RASTERIZE_FWD(WITH_T, WITH_UPSCALE, WITH_NORM) \
template __global__ void rasterize_forward_unified<WITH_T, WITH_UPSCALE, WITH_NORM>( \
    const uint32_t, const uint32_t, const uint32_t, const uint32_t, const dim3, const dim3, \
    const unsigned, const float, const float3, \
    const int32_t* __restrict__, const int32_t* __restrict__, \
    const float2* __restrict__, const float3* __restrict__, const float3* __restrict__, const float* __restrict__, \
    int* __restrict__, \
    float3* __restrict__, float3* __restrict__, float3* __restrict__, float3* __restrict__, \
    float* __restrict__, float* __restrict__, float* __restrict__, float* __restrict__, \
    float* __restrict__, float4* __restrict__);
INSTANTIATE_RASTERIZE_FWD(false, false, false)
INSTANTIATE_RASTERIZE_FWD(true, false, false)
INSTANTIATE_RASTERIZE_FWD(false, true, false)
INSTANTIATE_RASTERIZE_FWD(true, true, false)
INSTANTIATE_RASTERIZE_FWD(false, false, true)
INSTANTIATE_RASTERIZE_FWD(false, true, true)
#undef INSTANTIATE_RASTERIZE_FWD

__global__ void rasterize_forward_downscale_blend_alpha(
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
) {
    auto block = cg::this_thread_block();
    uint32_t image_id = block.group_index().x;
    int32_t tile_id = block.group_index().y * tile_bounds.x + block.group_index().z;
    unsigned i =
        block.group_index().y * tile_size + block.thread_index().y;
    unsigned j =
        block.group_index().z * tile_size + block.thread_index().x;

    // Offset per-image buffers
    const uint32_t pixels_per_image = img_size.x * img_size.y;
    tile_offsets += image_id * num_tiles_per_image;
    out_img += image_id * pixels_per_image;
    if (out_T) out_T += image_id * pixels_per_image;
    final_index += image_id * pixels_per_image;

    float px = (float)j + 0.5;
    float py = (float)i + 0.5;
    int32_t pix_id = i * img_size.x + j;

    bool inside = (i < img_size.y && j < img_size.x);
    bool done = !inside;
    // keep not rasterizing threads around for reading data

    // which gaussians to look through in this tile (prefix sum format)
    const int32_t range_start = tile_offsets[tile_id];
    const bool is_last_tile = (image_id == num_images - 1) && (tile_id == (int32_t)num_tiles_per_image - 1);
    const int32_t range_end = is_last_tile ? n_isects : tile_offsets[tile_id + 1];
    const int2 range = {range_start, range_end};

    const int block_size = block.size();
    int num_batches = (range.y - range.x + block_size - 1) / block_size;

    __shared__ int32_t id_batch[MAX_BLOCK_SIZE];
    __shared__ float2 xy_batch[MAX_BLOCK_SIZE];
    __shared__ float3 conic_batch[MAX_BLOCK_SIZE];
    __shared__ float opacity_batch[MAX_BLOCK_SIZE];
    __shared__ float2 sigma_batch[MAX_BLOCK_SIZE];
    __shared__ float4 nv_batch[MAX_BLOCK_SIZE];
    __shared__ float3 colors_batch[MAX_BLOCK_SIZE];

    int cur_idx = 0;
    int tr = block.thread_rank();
    float3 pix_out = {0.f, 0.f, 0.f};
    float pix_T = 1.f;

    // Downscale blend per-pixel state: transmittance as uniform box
    float T_val = 1.0f;
    float2 T_xy = {px, py};
    float2 T_wh = {1.0f, 1.0f};

    constexpr float kMinUvDiff = 0.01f;
    constexpr float kMaxUvDiff = 1e6f;
    constexpr float kMinT = 1e-4f;

    // each thread loads one gaussian at a time before rasterizing its designated pixel
    for (int b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(!inside) >= block_size) {
            break;  // end early if entire tile is done
        }

        int batch_start = range.x + block_size * b;
        int idx = batch_start + tr;
        if (idx < range.y) {
            // each thread fetch 1 gaussian from front to back
            int32_t g_id = gaussian_ids_grouped[idx];
            id_batch[tr] = g_id;
            xy_batch[tr] = xys[g_id];
            conic_batch[tr] = conics[g_id];
            opacity_batch[tr] = opacities ? opacities[g_id] : 1.0f;

            // Eigendecomposition of 2x2 precision matrix P = [[a,b],[b,c]]
            // Eigenvalues: λ = tr(P)/2 ± sqrt((tr(P)/2)² - det(P))
            // σ_i = 1/sqrt(λ_i), eigenvectors define principal axis frame
            const float3 cn = conics[g_id];
            const float prec_a = cn.x, prec_b = cn.y, prec_c = cn.z;
            const float half_tr = 0.5f * (prec_a + prec_c);
            const float disc = half_tr * half_tr - (prec_a * prec_c - prec_b * prec_b);
            const float root = sqrtf(fmaxf(0.f, disc));
            const float lp1 = half_tr + root;
            const float lp2 = half_tr - root;

            const float s1 = lp2 > 1e-12f ? rsqrtf(lp2) : 1e6f;
            const float s2 = lp1 > 1e-12f ? rsqrtf(lp1) : 1e6f;
            sigma_batch[tr] = {s1, s2};

            float2 ev1 = {prec_b, lp2 - prec_a};
            float len1 = rsqrtf(ev1.x * ev1.x + ev1.y * ev1.y);
            if (len1 > 1e12f) { ev1 = {1.f, 0.f}; len1 = 1.f; }
            float2 ev2 = {lp1 - prec_c, prec_b};
            float len2 = rsqrtf(ev2.x * ev2.x + ev2.y * ev2.y);
            if (len2 > 1e12f) { ev2 = {0.f, 1.f}; len2 = 1.f; }
            nv_batch[tr] = {ev1.x * len1, ev1.y * len1, ev2.x * len2, ev2.y * len2};
            colors_batch[tr] = colors[g_id];
        }

        // wait for other threads to collect the gaussians in batch
        block.sync();

        // process gaussians in the current batch for this pixel
        int batch_size = min(block_size, range.y - batch_start);
        for (int t = 0; (t < batch_size) && inside; ++t) {
            const float3 conic = conic_batch[t];
            const float2 xy = xy_batch[t];
            // d = μ - p (classical 3DGS convention: center - pixel)
            const float2 d = {xy.x - px, xy.y - py};
            const float sigma = 0.5f * (conic.x * d.x * d.x +
                                        conic.z * d.y * d.y) +
                                conic.y * d.x * d.y;
            const float opacity = opacity_batch[t];
            const float alpha = min(0.999f, opacity * __expf(-sigma));
            if (sigma < 0.f) { // || alpha < 1.f / SNUGBOX_ALPHA_INV) {
                continue;
            }

            const float3 c = colors_batch[t];

            const float2 sig = sigma_batch[t];
            const float sigma1 = sig.x, sigma2 = sig.y;
            const float4 nv = nv_batch[t];
            const float2 nv1 = {nv.x, nv.y};
            const float2 nv2 = {nv.z, nv.w};

            // Project transmittance window center into gaussian's principal axis frame
            // uv = R^T * (T_center - gaussian_center), where R = [nv1 | nv2]
            const float2 dt = {T_xy.x - xy.x, T_xy.y - xy.y};
            const float2 uv = {nv1.x * dt.x + nv1.y * dt.y,
                               nv2.x * dt.x + nv2.y * dt.y};
            // Approximate axis-aligned window in rotated frame via axis swap
            const bool swap_axes = !(fabsf(nv1.x) > fabsf(nv1.y));
            const float2 uv_len = swap_axes ? float2{T_wh.y, T_wh.x} : T_wh;

            // Normalized integration bounds: U = u/σ₁, V = v/σ₂
            const float inv_s1 = sigma1 > 1e-12f ? 1.f / sigma1 : 0.f;
            const float inv_s2 = sigma2 > 1e-12f ? 1.f / sigma2 : 0.f;
            const float U1 = (uv.x - 0.5f * uv_len.x) * inv_s1;
            const float U2 = (uv.x + 0.5f * uv_len.x) * inv_s1;
            const float V1 = (uv.y - 0.5f * uv_len.y) * inv_s2;
            const float V2 = (uv.y + 0.5f * uv_len.y) * inv_s2;

            const float du = U2 - U1, dv = V2 - V1;

            // Fallback to scalar alpha for degenerate integration ranges
            if (du < kMinUvDiff || dv < kMinUvDiff ||
                du > kMaxUvDiff || dv > kMaxUvDiff) {
                // Alpha-blending fallback for degenerate integration ranges
                const float weight = T_val * alpha;
                pix_out += c * weight;
                // T_xy and T_wh are not updated in fallback (Appendix B.1: numerical stability)
                T_val *= (1.f - alpha);
                if (out_T) pix_T = T_val;
                if (T_val < kMinT) { done = true; }
                cur_idx = batch_start + t;
                continue;
            }

            // Integrated alpha over transmittance window (eq.9):
            // α_avg = opacity * ∫∫_window G(u,v) du dv / area
            // Factorized: ∫G = (σ₁·[Φ(U2)-Φ(U1)]) · (σ₂·[Φ(V2)-Φ(V1)])
            const float3 mU1 = gaussian_moments_012(U1);
            const float3 mU2 = gaussian_moments_012(U2);
            const float3 mV1 = gaussian_moments_012(V1);
            const float3 mV2 = gaussian_moments_012(V2);

            const float intU_0 = sigma1 * (mU2.x - mU1.x);
            const float intV_0 = sigma2 * (mV2.x - mV1.x);
            const float area = uv_len.x * uv_len.y;
            const float avg_alpha = min(0.999f, opacity * intU_0 * intV_0 / area);
            if (avg_alpha < 1.f / SNUGBOX_ALPHA_INV_DOWNSCALE) { continue; }

            // Alpha-blending: weight = T_val * avg_alpha
            const float weight = T_val * avg_alpha;
            pix_out += c * weight;

            // Higher moments for transmittance window update (eq.10)
            const float s1_sq = sigma1 * sigma1;
            const float s2_sq = sigma2 * sigma2;
            const float intU_1 = s1_sq * (mU2.y - mU1.y);
            const float intV_1 = s2_sq * (mV2.y - mV1.y);
            const float intU_2 = s1_sq * sigma1 * (mU2.z - mU1.z);
            const float intV_2 = s2_sq * sigma2 * (mV2.z - mV1.z);

            // Transmittance moment update
            const float area_inv = 1.f / area;
            const float oi = opacity * area_inv;
            const float toi_intV0 = T_val * oi * intV_0;
            const float toi_intU0 = T_val * oi * intU_0;
            const float m_0 = T_val - weight;
            const float m_1_u = T_val * uv.x - toi_intV0 * intU_1;
            const float m_1_v = T_val * uv.y - toi_intU0 * intV_1;
            const float m_2_u = T_val * (uv.x * uv.x + uv_len.x * uv_len.x / 12.f)
                              - toi_intV0 * intU_2;
            const float m_2_v = T_val * (uv.y * uv.y + uv_len.y * uv_len.y / 12.f)
                              - toi_intU0 * intV_2;

            const float inv_m_0 = m_0 > 1e-7f ? 1.f / m_0 : 0.f;
            T_val = m_0;

            // New window center (eq.11a): μ' = m_1'/m_0', back to screen space
            const float mu = m_1_u * inv_m_0;
            const float mv = m_1_v * inv_m_0;
            T_xy.x = xy.x + mu * nv1.x + mv * nv2.x;
            T_xy.y = xy.y + mu * nv1.y + mv * nv2.y;

            // New window size (eq.11b): w' = sqrt(12·var'), var' = m_2'/m_0' - μ'²
            float var_u = m_2_u * inv_m_0 - mu * mu;
            float var_v = m_2_v * inv_m_0 - mv * mv;
            var_u = fmaxf(var_u, 0.001f);
            var_v = fmaxf(var_v, 0.001f);
            constexpr float sqrt12 = 3.464101615f;
            if (swap_axes) {
                T_wh = {sqrt12 * sqrtf(var_v), sqrt12 * sqrtf(var_u)};
            } else {
                T_wh = {sqrt12 * sqrtf(var_u), sqrt12 * sqrtf(var_v)};
            }

            if (out_T) pix_T = T_val;
            if (T_val < kMinT) { done = true; }

            cur_idx = batch_start + t;
        }
    }

    if (inside) {
        final_index[pix_id] = cur_idx;
        out_img[pix_id] = pix_out;
        if (out_T)
            out_T[pix_id] = pix_T;
    }
}

// Weighted sum variant: no transmittance window tracking, just integrate alpha over pixel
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
) {
    auto block = cg::this_thread_block();
    uint32_t image_id = block.group_index().x;
    int32_t tile_id = block.group_index().y * tile_bounds.x + block.group_index().z;
    unsigned i = block.group_index().y * tile_size + block.thread_index().y;
    unsigned j = block.group_index().z * tile_size + block.thread_index().x;

    const uint32_t pixels_per_image = img_size.x * img_size.y;
    tile_offsets += image_id * num_tiles_per_image;
    out_img += image_id * pixels_per_image;
    if (out_T) out_T += image_id * pixels_per_image;
    final_index += image_id * pixels_per_image;

    float px = (float)j + 0.5f;
    float py = (float)i + 0.5f;
    int32_t pix_id = i * img_size.x + j;

    bool inside = (i < img_size.y && j < img_size.x);

    const int32_t range_start = tile_offsets[tile_id];
    const bool is_last_tile = (image_id == num_images - 1) && (tile_id == (int32_t)num_tiles_per_image - 1);
    const int32_t range_end = is_last_tile ? n_isects : tile_offsets[tile_id + 1];
    const int2 range = {range_start, range_end};

    const int block_size = block.size();
    int num_batches = (range.y - range.x + block_size - 1) / block_size;

    __shared__ int32_t id_batch[MAX_BLOCK_SIZE];
    __shared__ float2 xy_batch[MAX_BLOCK_SIZE];
    __shared__ float3 conic_batch[MAX_BLOCK_SIZE];
    __shared__ float opacity_batch[MAX_BLOCK_SIZE];
    __shared__ float2 sigma_batch[MAX_BLOCK_SIZE];
    __shared__ float4 nv_batch[MAX_BLOCK_SIZE];
    __shared__ float3 colors_batch[MAX_BLOCK_SIZE];

    int cur_idx = 0;
    int tr = block.thread_rank();
    float3 pix_out = {0.f, 0.f, 0.f};
    float pix_T = 1.f;

    // Fixed pixel window (no transmittance tracking)
    const float2 pix_wh = {1.0f, 1.0f};

    constexpr float kMinUvDiff = 0.01f;
    constexpr float kMaxUvDiff = 1e6f;

    for (int b = 0; b < num_batches; ++b) {
        __syncthreads();

        int batch_start = range.x + block_size * b;
        int idx = batch_start + tr;
        if (idx < range.y) {
            int32_t g_id = gaussian_ids_grouped[idx];
            id_batch[tr] = g_id;
            xy_batch[tr] = xys[g_id];
            conic_batch[tr] = conics[g_id];
            opacity_batch[tr] = opacities ? opacities[g_id] : 1.0f;

            const float3 cn = conics[g_id];
            const float prec_a = cn.x, prec_b = cn.y, prec_c = cn.z;
            const float half_tr = 0.5f * (prec_a + prec_c);
            const float disc = half_tr * half_tr - (prec_a * prec_c - prec_b * prec_b);
            const float root = sqrtf(fmaxf(0.f, disc));
            const float lp1 = half_tr + root;
            const float lp2 = half_tr - root;

            const float s1 = lp2 > 1e-6f ? rsqrtf(lp2) : 1e3f;
            const float s2 = lp1 > 1e-6f ? rsqrtf(lp1) : 1e3f;
            sigma_batch[tr] = {s1, s2};

            float2 ev1 = {prec_b, lp2 - prec_a};
            float len1 = rsqrtf(ev1.x * ev1.x + ev1.y * ev1.y);
            if (len1 > 1e12f) { ev1 = {1.f, 0.f}; len1 = 1.f; }
            float2 ev2 = {lp1 - prec_c, prec_b};
            float len2 = rsqrtf(ev2.x * ev2.x + ev2.y * ev2.y);
            if (len2 > 1e12f) { ev2 = {0.f, 1.f}; len2 = 1.f; }
            nv_batch[tr] = {ev1.x * len1, ev1.y * len1, ev2.x * len2, ev2.y * len2};
            colors_batch[tr] = colors[g_id];
        }

        block.sync();

        int batch_size = min(block_size, range.y - batch_start);
        for (int t = 0; t < batch_size && inside; ++t) {
            const float3 conic = conic_batch[t];
            const float2 xy = xy_batch[t];
            const float2 d = {xy.x - px, xy.y - py};
            const float sigma = 0.5f * (conic.x * d.x * d.x + conic.z * d.y * d.y) + conic.y * d.x * d.y;
            const float opacity = opacity_batch[t];
            const float alpha = min(0.999f, opacity * __expf(-sigma));
            // if (sigma < 0.f || alpha < 1.f / SNUGBOX_ALPHA_INV) { continue; }
            if (sigma < 0.f) { continue; }

            const float3 c = colors_batch[t];

            const float2 sig = sigma_batch[t];
            const float sigma1 = sig.x, sigma2 = sig.y;
            const float4 nv = nv_batch[t];
            const float2 nv1 = {nv.x, nv.y};
            const float2 nv2 = {nv.z, nv.w};

            // Project pixel center into gaussian's principal axis frame
            const float2 dt = {px - xy.x, py - xy.y};
            const float2 uv = {nv1.x * dt.x + nv1.y * dt.y, nv2.x * dt.x + nv2.y * dt.y};
            const bool swap_axes = !(fabsf(nv1.x) > fabsf(nv1.y));
            const float2 uv_len = swap_axes ? float2{pix_wh.y, pix_wh.x} : pix_wh;

            const float inv_s1 = sigma1 > 1e-12f ? 1.f / sigma1 : 0.f;
            const float inv_s2 = sigma2 > 1e-12f ? 1.f / sigma2 : 0.f;
            const float U1 = (uv.x - 0.5f * uv_len.x) * inv_s1;
            const float U2 = (uv.x + 0.5f * uv_len.x) * inv_s1;
            const float V1 = (uv.y - 0.5f * uv_len.y) * inv_s2;
            const float V2 = (uv.y + 0.5f * uv_len.y) * inv_s2;

            const float du = U2 - U1, dv = V2 - V1;

            if (du < kMinUvDiff || dv < kMinUvDiff || du > kMaxUvDiff || dv > kMaxUvDiff) {
                // Fallback: use point-sampled alpha
                pix_out += c * alpha;
                if (out_T) pix_T *= (1.f - alpha);
                cur_idx = batch_start + t;
                continue;
            }

            const float mU1 = gaussian_moment_0(U1);
            const float mU2 = gaussian_moment_0(U2);
            const float mV1 = gaussian_moment_0(V1);
            const float mV2 = gaussian_moment_0(V2);

            const float intU_0 = sigma1 * (mU2 - mU1);
            const float intV_0 = sigma2 * (mV2 - mV1);
            const float area = uv_len.x * uv_len.y;
            const float avg_alpha = fminf(0.999f, fmaxf(0.f, opacity * intU_0 * intV_0 / area));
            if (!isfinite(avg_alpha) || avg_alpha < 1.f / SNUGBOX_ALPHA_INV_DOWNSCALE) { continue; }

            // Weighted sum: accumulate c * avg_alpha directly
            pix_out += c * avg_alpha;
            if (out_T) pix_T *= (1.f - avg_alpha);

            cur_idx = batch_start + t;
        }
    }

    if (inside) {
        final_index[pix_id] = cur_idx;
        out_img[pix_id] = pix_out;
        if (out_T) out_T[pix_id] = pix_T;
    }
}
