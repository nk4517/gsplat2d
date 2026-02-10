#include "config.h"
#include <cuda_runtime.h>
#include "third_party/glm/glm/glm.hpp"
#include "third_party/glm/glm/gtc/type_ptr.hpp"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <iostream>
#include "floatN.cuh"

// SnugBox: alpha threshold (1/255 default)
constexpr __device__ float SNUGBOX_ALPHA_INV = 255.f;
// SnugBox for downscale: larger extent for better coverage
constexpr __device__ float SNUGBOX_ALPHA_INV_DOWNSCALE = 5000.f;

constexpr __device__ float M_SQRT_PI_2 = 1.2533141373155003f;  // sqrt(pi/2)
constexpr __device__ float M_INV_SQRT_2 = 0.7071067811865475f;  // 1/sqrt(2)

// Fused computation of 0th, 1st, 2nd moments of normalized 1D gaussian
// at a single evaluation point. Shares exp/erf across all three.
// Returns {m0, m1, m2} where:
//   m0 = sqrt(pi/2) * erf(x/sqrt(2))           -- integral of N(0,1)
//   m1 = 1 - exp(-x^2/2)                        -- integral of u*N(0,1), via expm1f for precision near 0
//   m2 = m0 - x * exp(-x^2/2)                   -- integral of u^2*N(0,1)
__forceinline__ __device__ float3 gaussian_moments_012(const float x) {
    const float half_x_sq = 0.5f * x * x;
    const float erf_val = erff(x * M_INV_SQRT_2);
    const float m0 = M_SQRT_PI_2 * erf_val;
    const float m1 = -expm1f(-half_x_sq);
    const float e = expf(-half_x_sq);
    const float m2 = m0 - e * x;
    return {m0, m1, m2};
}

// 0th moment only (for weighted sum without transmittance window)
__forceinline__ __device__ float gaussian_moment_0(const float x) {
    return M_SQRT_PI_2 * erff(x * M_INV_SQRT_2);
}

inline __device__ void get_bbox(
    const float2 center,
    const float2 dims,
    const dim3 img_size,
    uint2 &bb_min,
    uint2 &bb_max
) {
    // get bounding box with center and dims, within bounds
    // bounding box coords returned in tile coords, inclusive min, exclusive max
    // clamp between 0 and tile bounds
    bb_min.x = min(max(0, (int)(center.x - dims.x)), img_size.x);
    bb_max.x = min(max(0, (int)(center.x + dims.x + 1)), img_size.x);
    bb_min.y = min(max(0, (int)(center.y - dims.y)), img_size.y);
    bb_max.y = min(max(0, (int)(center.y + dims.y + 1)), img_size.y);
}

inline __device__ void get_tile_bbox(
    const float2 pix_center,
    const float2 pix_extent,
    const dim3 tile_bounds,
    uint2 &tile_min,
    uint2 &tile_max,
    const int block_size
) {
    // gets gaussian dimensions in tile space, i.e. the span of a gaussian in
    // tile_grid (image divided into tiles)
    float2 tile_center = {
        pix_center.x / (float)block_size, pix_center.y / (float)block_size
    };
    float2 tile_extent = {
        pix_extent.x / (float)block_size, pix_extent.y / (float)block_size
    };
    get_bbox(tile_center, tile_extent, tile_bounds, tile_min, tile_max);
}

inline __device__ bool
compute_cov2d_bounds(const float3 cov2d, float opacity, float3 &conic, float2 &extent, bool for_downscale = false) {
    // find eigenvalues of 2d covariance matrix
    // expects upper triangular values of cov matrix as float3
    // then compute the radius and conic dimensions
    // the conic is the inverse cov2d matrix, represented here with upper
    // triangular values.
    float det = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
    if (det == 0.f)
        return false;
    float inv_det = 1.f / det;

    // conic = Sigma^-1, upper triangular: [a, b; b, c]
    float a = cov2d.z * inv_det;
    float b = -cov2d.y * inv_det;
    float c = cov2d.x * inv_det;
    conic = {a, b, c};

    // SnugBox (arXiv:2412.00578): tight AABB based on opacity threshold alpha >= 1/SNUGBOX_ALPHA
    // t = 2*log(SNUGBOX_ALPHA_INV*opacity), ellipse threshold
    float snugbox_alpha_inv = for_downscale ? SNUGBOX_ALPHA_INV_DOWNSCALE : SNUGBOX_ALPHA_INV;
    float t = 2.f * logf(snugbox_alpha_inv * opacity);
    if (t <= 0.f) {
        extent = {0.f, 0.f};
        return true;  // opacity too low, Gaussian invisible
    }

    // Eq. 16:
    // extent.x = sqrt(t*c / det_conic)
    // extent.y = sqrt(t*a / det_conic)
    // det(conic) = a*c - b^2 = 1/det(cov2d) = inv_det
    extent.x = ceilf(sqrtf(t * c / inv_det));
    extent.y = ceilf(sqrtf(t * a / inv_det));

    return true;
}

// compute vjp from df/d_conic to df/c_cov2d
inline __device__ void cov2d_to_conic_vjp(
    const float3 &conic, const float3 &v_conic, float3 &v_cov2d
) {
    glm::mat2 X = glm::mat2(conic.x, conic.y, conic.y, conic.z);
    glm::mat2 G = glm::mat2(v_conic.x, v_conic.y / 2.f, v_conic.y / 2.f, v_conic.z);
    glm::mat2 v_Sigma = -X * G * X;
    v_cov2d.x = v_Sigma[0][0];
    v_cov2d.y = v_Sigma[1][0] + v_Sigma[0][1];
    v_cov2d.z = v_Sigma[1][1];
}

namespace cg = cooperative_groups;

inline __device__ void warpSum3(float3& val, cg::thread_block_tile<32>& tile){
    val.x = cg::reduce(tile, val.x, cg::plus<float>());
    val.y = cg::reduce(tile, val.y, cg::plus<float>());
    val.z = cg::reduce(tile, val.z, cg::plus<float>());
}

inline __device__ void warpSum2(float2& val, cg::thread_block_tile<32>& tile){
    val.x = cg::reduce(tile, val.x, cg::plus<float>());
    val.y = cg::reduce(tile, val.y, cg::plus<float>());
}

inline __device__ void warpSum(float& val, cg::thread_block_tile<32>& tile){
    val = cg::reduce(tile, val, cg::plus<float>());
}

template<typename T>
__device__ void atomic_add_scaled(T* dst, int idx, const T& val, float coeff);

template<>
__device__ __forceinline__ void atomic_add_scaled<float3>(float3* dst, int idx, const float3& val, float coeff) {
    static_assert(sizeof(float3) == 3 * sizeof(float), "float3 has unexpected padding");
    float* p = (float*)dst;
    atomicAdd(&p[idx*3 + 0], val.x * coeff);
    atomicAdd(&p[idx*3 + 1], val.y * coeff);
    atomicAdd(&p[idx*3 + 2], val.z * coeff);
}

template<>
__device__ __forceinline__ void atomic_add_scaled<float2>(float2* dst, int idx, const float2& val, float coeff) {
    static_assert(sizeof(float2) == 2 * sizeof(float), "float2 has unexpected padding");
    float* p = (float*)dst;
    atomicAdd(&p[idx*2 + 0], val.x * coeff);
    atomicAdd(&p[idx*2 + 1], val.y * coeff);
}

template<>
__device__ __forceinline__ void atomic_add_scaled<float4>(float4* dst, int idx, const float4& val, float coeff) {
    static_assert(sizeof(float4) == 4 * sizeof(float), "float4 has unexpected padding");
    float* p = (float*)dst;
    atomicAdd(&p[idx*4 + 0], val.x * coeff);
    atomicAdd(&p[idx*4 + 1], val.y * coeff);
    atomicAdd(&p[idx*4 + 2], val.z * coeff);
    atomicAdd(&p[idx*4 + 3], val.w * coeff);
}

template<>
__device__ __forceinline__ void atomic_add_scaled<float5>(float5* dst, int idx, const float5& val, float coeff) {
    static_assert(sizeof(float5) == 5 * sizeof(float), "float5 has unexpected padding");
    float* p = (float*)dst;
    #pragma unroll
    for (int i = 0; i < 5; ++i)
        atomicAdd(&p[idx*5 + i], val.data[i] * coeff);
}

template<>
__device__ __forceinline__ void atomic_add_scaled<float>(float* dst, int idx, const float& val, float coeff) {
    atomicAdd(&dst[idx], val * coeff);
}
