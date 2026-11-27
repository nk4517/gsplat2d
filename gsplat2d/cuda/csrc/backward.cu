#include "backward.cuh"
#include "helpers.cuh"
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;


__global__ void project_gaussians_backward_kernel(
    const int num_points,
    const float2* __restrict__ extents,
    const float3* __restrict__ conics,
    const float2* __restrict__ v_xy,
    const float3* __restrict__ v_conic,
    float3* __restrict__ v_cov2d,
    float2* __restrict__ v_mean2d
) {
    unsigned idx = cg::this_grid().thread_rank(); // idx of thread within grid
    if (idx >= num_points || (extents[idx].x <= 0.f || extents[idx].y <= 0.f)) {
        return;
    }

    v_mean2d[idx].x = v_xy[idx].x;
    v_mean2d[idx].y = v_xy[idx].y;

    // get v_cov2d
    cov2d_to_conic_vjp(conics[idx], v_conic[idx], v_cov2d[idx]);
}

__global__ void project_gaussians_backward_kernel_cholesky(
    const int num_points,
    const float2* __restrict__ extents,
    const float3* __restrict__ cholesky,
    const float3* __restrict__ conics,
    const float2* __restrict__ v_xy,
    const float3* __restrict__ v_conic,
    unsigned extras,
    float3* __restrict__ v_cholesky,
    float2* __restrict__ v_mean2d
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_points || (extents[idx].x <= 0.f || extents[idx].y <= 0.f)) {
        return;
    }

    v_mean2d[idx].x = v_xy[idx].x;
    v_mean2d[idx].y = v_xy[idx].y;

    // get v_cov2d first
    float3 v_cov2d;
    cov2d_to_conic_vjp(conics[idx], v_conic[idx], v_cov2d);

    // chain rule: v_cholesky from v_cov2d
    // cov2d = [l11^2, l11*l21, l21^2 + l22^2]
    // v_l11 = 2*l11*v_a + l21*v_b
    // v_l21 = l11*v_b + 2*l21*v_c
    // v_l22 = 2*l22*v_c
    float3 chol = cholesky[idx];
    float raw_x = chol.x;
    float raw_z = chol.z;
    const bool raw_cholesky = extras & EXTRAS_SOFTPLUS_CHOLESKY_DIAG;
    float l11 = raw_cholesky ? log1pf(expf(raw_x)) : raw_x;
    float l21 = chol.y;
    float l22 = raw_cholesky ? log1pf(expf(raw_z)) : raw_z;
    float v_a = v_cov2d.x;
    float v_b = v_cov2d.y;
    float v_c = v_cov2d.z;

    float v_l11 = 2.f * l11 * v_a + l21 * v_b;
    float v_l21 = l11 * v_b + 2.f * l21 * v_c;
    float v_l22 = 2.f * l22 * v_c;

    // Chain through softplus derivative: d(softplus(x))/dx = sigmoid(x)
    if (raw_cholesky) {
        float sig_x = 1.f / (1.f + expf(-raw_x));
        float sig_z = 1.f / (1.f + expf(-raw_z));
        v_l11 *= sig_x;
        v_l22 *= sig_z;
    }

    bool all_finite = isfinite(v_l11) & isfinite(v_l21) & isfinite(v_l22);
    v_cholesky[idx] = all_finite ? float3{v_l11, v_l21, v_l22} : float3{0.f, 0.f, 0.f};
}


/**
 * Backward pass for weighted sum rasterization with gradient-aware upscaling
 * 
 * ============================================================================
 * NOTE: UNSORTED WEIGHTED SUM vs SORTED ALPHA-COMPOSITING
 * ============================================================================
 * 
 * This implementation uses unsorted weighted sum (no depth sorting).
 * The original 3DGS uses sorted alpha-compositing with final_idx to track
 * early termination when transmittance T < threshold. final_idx optimization
 * is incompatible with unsorted rendering: without depth ordering, there is
 * no "tail" of low-visibility gaussians that can be safely skipped.
 * 
 * ============================================================================
 * NOTE: NO WEIGHT NORMALIZATION (I_norm = I/W)
 * ============================================================================
 * 
 * Weight normalization (dividing accumulated color by sum of alphas) provides
 * no noticeable quality improvement over penalty-based color clamping.
 * 
 * Additional complexity if normalization were used:
 * 
 * - Backward: I_norm = I/W requires storing both I_norm and W, gradients
 *   become (c - I_norm)/W instead of c, adding divisions per gaussian per pixel.
 * 
 * - Upscale derivatives: ∂I_norm/∂x involves quotient rule terms
 *   (I_x*W - I*W_x)/W², requiring W_x, W_y, W_xy storage.
 * 
 * ============================================================================
 * MATHEMATICAL DERIVATION
 * ============================================================================
 * 
 * Forward outputs (all per-pixel):
 *   I(x,y)      = Σ c_i * α_i           -- color image
 *   ∂I/∂x       = Σ c_i * α_x,i         -- image x-gradient  
 *   ∂I/∂y       = Σ c_i * α_y,i         -- image y-gradient
 *   ∂²I/∂x∂y    = Σ c_i * α_xy,i        -- mixed partial
 *   T           = Π (1 - α_i)           -- transmittance
 * 
 * where for each gaussian i:
 *   d = [μ_x - px, μ_y - py]            -- center-to-pixel offset (classical 3DGS)
 *   σ = 0.5*(a*d_x² + c*d_y²) + b*d_x*d_y   -- quadratic form (conic = {a,b,c})
 *   α = exp(-σ)                         -- gaussian weight
 *   
 *   g_x = ∂σ/∂d_x = a*d_x + b*d_y       -- gradient of σ w.r.t. d
 *   g_y = ∂σ/∂d_y = b*d_x + c*d_y
 *   
 *   Since d = μ - p, ∂d/∂p = -1, so:
 *   α_x  = ∂α/∂p_x = α * g_x            -- (chain: -α * g_x * (-1))
 *   α_y  = ∂α/∂p_y = α * g_y
 *   α_xy = ∂²α/∂p_x∂p_y = α * (g_x * g_y - b)
 * 
 * Incoming gradients from loss (via spline upscaler):
 *   v_I   = ∂L/∂I
 *   v_dx  = ∂L/∂(∂I/∂x)
 *   v_dy  = ∂L/∂(∂I/∂y)
 *   v_dxy = ∂L/∂(∂²I/∂x∂y)
 *   v_T   = ∂L/∂T
 * 
 * ============================================================================
 * ALPHA-BLENDING (SORTED) vs UNSORTED WEIGHTED SUM
 * ============================================================================
 * 
 * Alpha-blending backward: ∂L/∂α_i = v_out · c_i · T_{i-1}, where
 * T_{i-1} = Π_{j<i}(1-α_j). Gradient of i-th splat depends on all preceding
 * splats in depth-sorted order. Requires reverse sequential iteration
 * maintaining recurrent state T_{i-1}.
 * 
 * Weighted sum backward: ∂L/∂α_i = dot(c_i, v_out). Each gaussian gradient
 * depends only on its own color and per-pixel v_out. Full independence.
 * 
 * Consequence: no depth sorting, no recurrent state (T_{i-1}, buffer).
 * Gaussians within tile can be processed in arbitrary order.
 * 
 * For upscale gradients (image derivatives), alpha-blending uses recurrent
 * accumulation (arXiv:2503.14171 Eq. 50-52):
 *   ∂A_i/∂x = ∂A_{i-1}/∂x·(1-α_i) + (1-A_{i-1})·∂α_i/∂x
 *   ∂²A_i/∂x∂y = ∂²A_{i-1}/∂x∂y·(1-α_i) + (1-A_{i-1})·∂²α_i/∂x∂y
 *                - ∂A_{i-1}/∂x·∂α_i/∂y - ∂A_{i-1}/∂y·∂α_i/∂x
 * 
 * Weighted sum uses S-formulation via logarithmic derivative of T = Π(1-α_i):
 *   ln(T) = Σln(1-α_i)  =>  d(ln T)/dx = -S_x  =>  dT/dx = -T·S_x
 *   where S_x = Σ(∂α_i/∂x / (1-α_i))
 *   d²T/dxdy = T·(S_x·S_y - S_xy - S_xy_cross)
 * 
 * S_xy_cross = Σ(∂α/∂x·∂α/∂y)/(1-α)² — cross-product sum that cannot be
 * reconstructed from S_x, S_y, S_xy alone (Σ(a_i·b_i) ≠ f(Σa_i, Σb_i)).
 * Corresponds to cross-terms ∂A_{i-1}/∂x·∂α_i/∂y + ∂A_{i-1}/∂y·∂α_i/∂x
 * in the recurrent formulation.
 * 
 * Alpha-blending backward computes cross-terms on the fly during reverse
 * iteration via recurrent state. Weighted sum precomputes S_xy_cross in
 * forward and stores per-pixel (1 float overhead).
 * 
 * Per-splat gradient independence preserved: backward reads per-pixel
 * constants (T, T_dx, T_dy, T_dxy, S_xy_cross) stored in forward;
 * S_x, S_y, S_xy are recovered from T derivatives (S_x = -T_dx/T, etc.).
 * no dependency on processing order of other gaussians.
 * 
 * GRADIENTS W.R.T. TRANSMITTANCE T
 * ============================================================================
 * 
 * T = Π_i (1 - α_i)
 * ∂T/∂α_k = -T / (1 - α_k)
 * 
 * Contribution to v_α from T:
 *   v_α += v_T * ∂T/∂α = -v_T * T / (1 - α)
 * 
 * ============================================================================
 * GRADIENTS W.R.T. COLOR c_k
 * ============================================================================
 * 
 * ∂L/∂c_k = v_I * α_k + v_dx * α_x,k + v_dy * α_y,k + v_dxy * α_xy,k
 * 
 * ============================================================================
 * GRADIENTS W.R.T. GAUSSIAN PARAMETERS (via chain rule through α)
 * ============================================================================
 * 
 * Intermediate "virtual gradients" on α and its derivatives:
 *   v_α   = dot(v_I, c) - v_T * T / (1 - α)
 *   v_αx  = dot(v_dx, c) - v_T_dx * T / (1 - α)
 *   v_αy  = dot(v_dy, c) - v_T_dy * T / (1 - α)
 *   v_αxy = dot(v_dxy, c) - v_T_dxy * T / (1 - α)
 * 
 * ============================================================================
 * GRADIENTS W.R.T. POSITION μ
 * ============================================================================
 * 
 * Note: d = μ - p, so ∂d/∂μ = +1, ∂σ/∂μ = g, ∂α/∂μ = -α*g
 * 
 * ∂α/∂μ_x = -α * g_x
 * ∂α/∂μ_y = -α * g_y
 * 
 * ∂α_x/∂μ_x = α * (a - g_x²)
 * ∂α_x/∂μ_y = α * (b - g_x * g_y)
 * 
 * ∂α_y/∂μ_x = α * (b - g_x * g_y)
 * ∂α_y/∂μ_y = α * (c - g_y²)
 * 
 * ∂α_xy/∂μ_x = α * (-g_x² * g_y + 2*b*g_x + a*g_y)
 * ∂α_xy/∂μ_y = α * (-g_x * g_y² + 2*b*g_y + c*g_x)
 * 
 * Total:
 * ∂L/∂μ_x = v_α * (-α * g_x) 
 *         + v_αx * α * (a - g_x²)
 *         + v_αy * α * (b - g_x * g_y)
 *         + v_αxy * α * (-g_x² * g_y + 2*b*g_x + a*g_y)
 * 
 * ∂L/∂μ_y = v_α * (-α * g_y)
 *         + v_αx * α * (b - g_x * g_y)
 *         + v_αy * α * (c - g_y²)
 *         + v_αxy * α * (-g_x * g_y² + 2*b*g_y + c*g_x)
 * 
 * ============================================================================
 * GRADIENTS W.R.T. CONIC (inverse covariance) {a, b, c}
 * ============================================================================
 * 
 * ∂σ/∂a = 0.5*d_x²,  ∂σ/∂b = d_x*d_y,  ∂σ/∂c = 0.5*d_y²
 * ∂g_x/∂a = d_x,     ∂g_x/∂b = d_y,    ∂g_x/∂c = 0
 * ∂g_y/∂a = 0,       ∂g_y/∂b = d_x,    ∂g_y/∂c = d_y
 * 
 * ∂α/∂a = -α * 0.5 * d_x²
 * ∂α/∂b = -α * d_x * d_y
 * ∂α/∂c = -α * 0.5 * d_y²
 * 
 * ∂α_x/∂a = α * (d_x - 0.5 * d_x² * g_x)
 * ∂α_x/∂b = α * (d_y - d_x * d_y * g_x)
 * ∂α_x/∂c = -α * 0.5 * d_y² * g_x
 * 
 * ∂α_y/∂a = -α * 0.5 * d_x² * g_y
 * ∂α_y/∂b = α * (d_x - d_x * d_y * g_y)
 * ∂α_y/∂c = α * (d_y - 0.5 * d_y² * g_y)
 * 
 * Let P = g_x * g_y - b (the term in α_xy = α * P)
 * ∂α_xy/∂a = α * (-0.5 * d_x² * P + d_x * g_y)
 * ∂α_xy/∂b = α * (-d_x * d_y * P + d_y * g_y + d_x * g_x - 1)
 * ∂α_xy/∂c = α * (-0.5 * d_y² * P + d_y * g_x)
 * 
 * Total for each conic component combines all four gradient paths.
 */


// ============================================================================
// Math shared by the per-pixel and per-splat variants of the rasterization backward
// ============================================================================

// Per-pixel constants of the backward pass, grouped by the template flag that needs them
// (the per-splat kernel keeps in shared memory only the groups of its instantiation)
struct PixelUpscaleCotangents {
    float3 v_dx, v_dy, v_dxy;
};

struct PixelTCotangents {
    float pix_T;
    float v_T_pix_T;                // v_T * T
    float v_T_dx, v_T_dy, v_T_dxy;  // WITH_UPSCALE_GRADS
    float S_x, S_y, Q;              // WITH_UPSCALE_GRADS: S_x = -T_dx / T, S_y = -T_dy / T, Q = T_dxy / T
};

struct PixelNormCotangents {
    float v_W, v_W_dx, v_W_dy, v_W_dxy;
};

struct PixelCotangents {
    float3 v_out;
    PixelUpscaleCotangents up;  // WITH_UPSCALE_GRADS
    PixelTCotangents tm;        // WITH_T
    PixelNormCotangents norm;   // WITH_NORM
};

// Splat parameters as the rasterizer uses them: activations applied, alpha threshold precomputed
struct SplatParams {
    float2 xy;
    float3 conic;
    float3 rgb;
    float opacity;
    float log_alpha_thresh;
};

// Gradients of one splat: contribution of a single pixel or a sum over pixels
struct SplatGrads {
    float3 v_rgb;
    float3 v_conic;
    float2 v_xy;
    float v_opacity;
};

// Reads the incoming gradients of one pixel and chains them once to the constants used by
// every (splat, pixel) pair. Buffers of disabled template flags are not read.
template<bool WITH_T, bool WITH_UPSCALE_GRADS, bool WITH_NORM>
__forceinline__ __device__ PixelCotangents load_pixel_cotangents(
    const uint32_t pix_id,
    const float norm_eps,
    const float* __restrict__ out_T,
    const float* __restrict__ out_T_dx,
    const float* __restrict__ out_T_dy,
    const float* __restrict__ out_T_dxy,
    const float* __restrict__ out_S_xy_cross,
    const float3* __restrict__ out_img,
    const float3* __restrict__ out_img_dx,
    const float3* __restrict__ out_img_dy,
    const float3* __restrict__ out_img_dxy,
    const float4* __restrict__ out_weights,
    const float3* __restrict__ v_out_img,
    const float3* __restrict__ v_out_img_dx,
    const float3* __restrict__ v_out_img_dy,
    const float3* __restrict__ v_out_img_dxy,
    const float* __restrict__ v_out_T,
    const float* __restrict__ v_out_T_dx,
    const float* __restrict__ v_out_T_dy,
    const float* __restrict__ v_out_T_dxy
) {
    float3 v_out = v_out_img[pix_id];
    float v_T_val = 0.f;
    float v_T_dx_val = 0.f, v_T_dy_val = 0.f, v_T_dxy_val = 0.f;
    float S_x = 0.f, S_y = 0.f, Q = 0.f;
    float3 v_dx = {0.f, 0.f, 0.f}, v_dy = {0.f, 0.f, 0.f}, v_dxy = {0.f, 0.f, 0.f};
    float pix_T = 1.f;
    if constexpr (WITH_UPSCALE_GRADS) {
        v_dx = v_out_img_dx[pix_id];
        v_dy = v_out_img_dy[pix_id];
        v_dxy = v_out_img_dxy[pix_id];
    }
    if constexpr (WITH_T) {
        pix_T = out_T[pix_id];
        v_T_val = v_out_T[pix_id];
        if constexpr (WITH_UPSCALE_GRADS) {
            v_T_dx_val = v_out_T_dx[pix_id];
            v_T_dy_val = v_out_T_dy[pix_id];
            v_T_dxy_val = v_out_T_dxy[pix_id];
            // Recover S from T derivatives: T_dx = -T * S_x => S_x = -T_dx / T
            if (pix_T > 1e-8f) {
                float inv_T = 1.f / pix_T;
                S_x = -out_T_dx[pix_id] * inv_T;
                S_y = -out_T_dy[pix_id] * inv_T;
                // T_dxy = T * (S_x * S_y - S_xy - S_xy_cross) = T * Q
                Q = out_T_dxy[pix_id] * inv_T;
            }
        }
    }
    const float v_T_pix_T = v_T_val * pix_T;

    // WITH_NORM: incoming gradients are w.r.t. the normalized outputs
    //   N = (I + eps * bg) / D, D = W + eps, N_x = (I_x - N W_x) / D, N_y = (I_y - N W_y) / D,
    //   N_xy = (I_xy - N_x W_y - N_y W_x - N W_xy) / D.
    // They are chained once per pixel to the raw sums: v_out / v_dx / v_dy / v_dxy become
    // v_I / v_I_x / v_I_y / v_I_xy, v_W* are gradients w.r.t. W = sum(alpha_i) and its derivatives
    // (added to v_alpha* of every gaussian).
    float v_W = 0.f, v_W_dx = 0.f, v_W_dy = 0.f, v_W_dxy = 0.f;
    if constexpr (WITH_NORM) {
        const float4 wq = out_weights[pix_id];  // {W, W_x, W_y, W_xy}
        const float inv_D = 1.f / (wq.x + norm_eps);
        const float3 n = out_img[pix_id];
        if constexpr (WITH_UPSCALE_GRADS) {
            const float3 n_x = out_img_dx[pix_id];
            const float3 n_y = out_img_dy[pix_id];
            const float3 n_xy = out_img_dxy[pix_id];
            // total cotangents of N_xy, N_x, N_y, N
            const float3 u_xy = v_dxy;
            const float3 u_x = v_dx - u_xy * (wq.z * inv_D);
            const float3 u_y = v_dy - u_xy * (wq.y * inv_D);
            const float3 u = v_out - (u_x * wq.y + u_y * wq.z + u_xy * wq.w) * inv_D;
            v_W = -(dot(u, n) + dot(u_x, n_x) + dot(u_y, n_y) + dot(u_xy, n_xy)) * inv_D;
            v_W_dx = -(dot(u_x, n) + dot(u_xy, n_y)) * inv_D;
            v_W_dy = -(dot(u_y, n) + dot(u_xy, n_x)) * inv_D;
            v_W_dxy = -dot(u_xy, n) * inv_D;
            v_out = u * inv_D;
            v_dx = u_x * inv_D;
            v_dy = u_y * inv_D;
            v_dxy = u_xy * inv_D;
        } else {
            v_W = -dot(v_out, n) * inv_D;
            v_out = v_out * inv_D;
        }
    }

    return {
        v_out,
        {v_dx, v_dy, v_dxy},
        {pix_T, v_T_pix_T, v_T_dx_val, v_T_dy_val, v_T_dxy_val, S_x, S_y, Q},
        {v_W, v_W_dx, v_W_dy, v_W_dxy}
    };
}

__forceinline__ __device__ SplatParams load_splat_params(
    const int32_t g_id,
    const unsigned extras,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float3* __restrict__ rgbs,
    const float* __restrict__ opacities
) {
    float3 c = rgbs[g_id];
    float o = opacities ? opacities[g_id] : 1.0f;
    if (extras & EXTRAS_SIGMOID_COLORS_OPACITIES) {
        c.x = 1.f / (1.f + __expf(-c.x));
        c.y = 1.f / (1.f + __expf(-c.y));
        c.z = 1.f / (1.f + __expf(-c.z));
        if (opacities) {
            o = 1.f / (1.f + __expf(-o));
        }
    }
    return {xys[g_id], conics[g_id], c, o, logf(SNUGBOX_ALPHA_INV * o)};
}

// Alpha test of one (splat, pixel) pair, same as in the forward pass.
// Returns false if the splat does not contribute to the pixel; otherwise sets d, vis, alpha.
__forceinline__ __device__ bool splat_alpha_at_pixel(
    const float px,
    const float py,
    const SplatParams& splat,
    float2& d,
    float& vis,
    float& alpha
) {
    const float3 conic = splat.conic;
    // d = μ - p (classical 3DGS convention: center - pixel)
    d = {splat.xy.x - px, splat.xy.y - py};
    const float sigma = 0.5f * (conic.x * d.x * d.x +
                                conic.z * d.y * d.y) +
                        conic.y * d.x * d.y;
    if (sigma < 0.f || sigma > splat.log_alpha_thresh) {
        return false;
    }
    vis = __expf(-sigma);
    alpha = min(0.999f, splat.opacity * vis);
    return true;
}

// VJP of one (splat, pixel) pair that passed splat_alpha_at_pixel: contribution of the pixel
// to the gradients of the splat. need_* = false: gradient not requested, its math is skipped
// and the field stays zero.
template<bool WITH_T, bool WITH_UPSCALE_GRADS, bool WITH_NORM>
__forceinline__ __device__ SplatGrads splat_pixel_vjp(
    const SplatParams& splat,
    const float2 d,
    const float vis,
    const float alpha,
    const PixelCotangents& pix,
    const bool need_rgb,
    const bool need_xy,
    const bool need_opacity
) {
    SplatGrads grads = {};
    const float3 conic = splat.conic;
    const float3 c = splat.rgb;
    float v_alpha = dot(c, pix.v_out) - pix.tm.v_T_pix_T / (1.f - alpha);
    if constexpr (WITH_NORM) {
        v_alpha += pix.norm.v_W;
    }

    // ∂L/∂c = v_I * α
    if (need_rgb) {
        grads.v_rgb = pix.v_out * alpha;
    }

    // g_x, g_y = gradient of sigma w.r.t. d
    const float dx = d.x, dy = d.y;
    const float dx2 = dx * dx, dy2 = dy * dy, dxdy = dx * dy;
    const float c_a = conic.x, c_b = conic.y, c_c = conic.z;
    const float g_x = c_a * dx + c_b * dy;
    const float g_y = c_b * dx + c_c * dy;

    // Cotangents of the pixel derivatives of α. v_alpha is completed here as well:
    // T_dx, T_dy, T_dxy depend on α itself, not only on α_x, α_y, α_xy.
    float v_alpha_x = 0.f, v_alpha_y = 0.f, v_alpha_xy = 0.f;
    if constexpr (WITH_UPSCALE_GRADS) {
        const float3 v_dx = pix.up.v_dx, v_dy = pix.up.v_dy, v_dxy = pix.up.v_dxy;
        // α_x = α * g_x, α_y = α * g_y (since ∂d/∂p = -1)
        const float alpha_x = alpha * g_x;
        const float alpha_y = alpha * g_y;
        // α_xy = α * (g_x * g_y - b)
        const float alpha_xy = alpha * (g_x * g_y - c_b);

        if (need_rgb) {
            grads.v_rgb += v_dx * alpha_x + v_dy * alpha_y + v_dxy * alpha_xy;
        }

        v_alpha_x = dot(v_dx, c);
        v_alpha_y = dot(v_dy, c);
        v_alpha_xy = dot(v_dxy, c);
        if constexpr (WITH_NORM) {
            v_alpha_x += pix.norm.v_W_dx;
            v_alpha_y += pix.norm.v_W_dy;
            v_alpha_xy += pix.norm.v_W_dxy;
        }

        if constexpr (WITH_T) {
            const float oma_inv = __frcp_rn(1.f - alpha);
            const float T_over_oma = pix.tm.pix_T * oma_inv;
            const float vTdx_Toma = pix.tm.v_T_dx * T_over_oma;
            const float vTdy_Toma = pix.tm.v_T_dy * T_over_oma;
            const float vTdxy_Toma = pix.tm.v_T_dxy * T_over_oma;
            // r_* = α_* / (1-α): terms of S_x, S_y, S_xy of this gaussian
            const float r_x = alpha_x * oma_inv;
            const float r_y = alpha_y * oma_inv;
            const float r_xy = alpha_xy * oma_inv;

            // T_dx = -T * S_x, T_dxy = T * (S_x * S_y - S_xy - S_xy_cross):
            // ∂T_dx/∂α_x = -T/(1-α),  ∂T_dxy/∂α_xy = -T/(1-α)
            // ∂T_dxy/∂α_x = T/(1-α) * (S_y - r_y),  ∂T_dxy/∂α_y = T/(1-α) * (S_x - r_x)
            v_alpha_x += -vTdx_Toma + vTdxy_Toma * (pix.tm.S_y - r_y);
            v_alpha_y += -vTdy_Toma + vTdxy_Toma * (pix.tm.S_x - r_x);
                        v_alpha_xy -= vTdxy_Toma;

            // ∂T_dx/∂α = T/(1-α) * (S_x - r_x), same for y
            // ∂T_dxy/∂α = T/(1-α) * (-Q + S_y * r_x + S_x * r_y - r_xy - 2 * r_x * r_y), Q = T_dxy / T
            v_alpha += vTdx_Toma * (pix.tm.S_x - r_x)
                     + vTdy_Toma * (pix.tm.S_y - r_y)
                     + vTdxy_Toma * (-pix.tm.Q + pix.tm.S_y * r_x + pix.tm.S_x * r_y - r_xy - 2.f * r_x * r_y);
        }
    }

    // α, α_x, α_y, α_xy are all proportional to opacity: ∂α_*/∂o = α_* / o
    if (need_opacity) {
        grads.v_opacity = vis * v_alpha;
        if constexpr (WITH_UPSCALE_GRADS) {
            grads.v_opacity += vis * (v_alpha_x * g_x + v_alpha_y * g_y + v_alpha_xy * (g_x * g_y - c_b));
        }
    }

    // ∂α/∂σ = -α, ∂σ/∂conic uses d directly
    const float v_sigma = -alpha * v_alpha;
    grads.v_conic = {0.5f * v_sigma * dx2,
                     v_sigma * dxdy,
                     0.5f * v_sigma * dy2};

    // ∂α/∂μ = -α * g (since d = μ - p, ∂d/∂μ = +1, ∂σ/∂μ = g, ∂α/∂μ = -α*g)
    if (need_xy) {
        grads.v_xy = {-alpha * v_alpha * g_x, -alpha * v_alpha * g_y};
    }

    if constexpr (WITH_UPSCALE_GRADS) {
        // Position gradients from α derivatives (∂α_x/∂μ, ∂α_y/∂μ, ∂α_xy/∂μ)
        // Note: no minus sign here unlike ∂α/∂μ = -α*g
        // For ∂α_x/∂μ_x = ∂(α*g_x)/∂μ_x = (∂α/∂μ_x)*g_x + α*(∂g_x/∂μ_x) = (-α*g_x)*g_x + α*a = α*(a - g_x²)
        // The minus from ∂α/∂μ is absorbed into the final formulas.
        const float gx2 = g_x * g_x, gy2 = g_y * g_y, gxgy = g_x * g_y;
        if (need_xy) {
            grads.v_xy.x += alpha * (v_alpha_x * (c_a - gx2) + v_alpha_y * (c_b - gxgy) + v_alpha_xy * (-gx2 * g_y + 2.f * c_b * g_x + c_a * g_y));
            grads.v_xy.y += alpha * (v_alpha_x * (c_b - gxgy) + v_alpha_y * (c_c - gy2) + v_alpha_xy * (-g_x * gy2 + 2.f * c_b * g_y + c_c * g_x));
        }

        // Conic gradients from α derivatives
        const float P = gxgy - c_b;
        grads.v_conic.x += alpha * (v_alpha_x * (dx - 0.5f * dx2 * g_x) + v_alpha_y * (-0.5f * dx2 * g_y) + v_alpha_xy * (-0.5f * dx2 * P + dx * g_y));
        grads.v_conic.y += alpha * (v_alpha_x * (dy - dxdy * g_x) + v_alpha_y * (dx - dxdy * g_y) + v_alpha_xy * (-dxdy * P + dy * g_y + dx * g_x - 1.f));
        grads.v_conic.z += alpha * (v_alpha_x * (-0.5f * dy2 * g_x) + v_alpha_y * (dy - 0.5f * dy2 * g_y) + v_alpha_xy * (-0.5f * dy2 * P + dy * g_x));
    }
    return grads;
}

// Chains the summed gradients of splat g through the color / opacity activations and adds
// them to the output buffers. nullptr buffer = gradient not requested.
__forceinline__ __device__ void atomic_add_splat_grads(
    const int32_t g,
    const SplatParams& splat,
    SplatGrads grads,
    const float2 v_xy_abs_sum,
    const unsigned extras,
    float2* __restrict__ v_xy,
    float2* __restrict__ v_xy_abs,
    float3* __restrict__ v_conic,
    float3* __restrict__ v_rgb,
    float* __restrict__ v_opacity
) {
    if (extras & EXTRAS_SIGMOID_COLORS_OPACITIES) {
        const float3 c = splat.rgb;
        grads.v_rgb.x *= c.x * (1.f - c.x);
        grads.v_rgb.y *= c.y * (1.f - c.y);
        grads.v_rgb.z *= c.z * (1.f - c.z);
        if (v_opacity) {
            const float o = splat.opacity;
            grads.v_opacity *= o * (1.f - o);
        }
    }
    if (v_rgb) {
        float* v_rgb_ptr = (float*)(v_rgb);
        atomicAdd(v_rgb_ptr + 3*g + 0, grads.v_rgb.x);
        atomicAdd(v_rgb_ptr + 3*g + 1, grads.v_rgb.y);
        atomicAdd(v_rgb_ptr + 3*g + 2, grads.v_rgb.z);
    }

    float* v_conic_ptr = (float*)(v_conic);
    atomicAdd(v_conic_ptr + 3*g + 0, grads.v_conic.x);
    atomicAdd(v_conic_ptr + 3*g + 1, grads.v_conic.y);
    atomicAdd(v_conic_ptr + 3*g + 2, grads.v_conic.z);

    if (v_xy) {
        float* v_xy_ptr = (float*)(v_xy);
        atomicAdd(v_xy_ptr + 2*g + 0, grads.v_xy.x);
        atomicAdd(v_xy_ptr + 2*g + 1, grads.v_xy.y);
    }

    if (v_xy_abs) {
        float* v_xy_abs_ptr = (float*)(v_xy_abs);
        atomicAdd(v_xy_abs_ptr + 2*g + 0, v_xy_abs_sum.x);
        atomicAdd(v_xy_abs_ptr + 2*g + 1, v_xy_abs_sum.y);
    }

    if (v_opacity) {
        atomicAdd(v_opacity + g, grads.v_opacity);
    }
}


template<bool WITH_T, bool WITH_UPSCALE_GRADS, bool WITH_NORM>
__global__ void rasterize_backward_kernel_unified(
    const uint32_t num_images,
    const uint32_t num_tiles_per_image,
    const uint32_t tile_size,
    const uint32_t n_isects,
    const dim3 tile_bounds,
    const dim3 img_size,
    const unsigned extras,
    const float norm_eps,
    const int32_t* __restrict__ gaussian_ids_grouped,
    const int32_t* __restrict__ tile_offsets,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float3* __restrict__ rgbs,
    const float* __restrict__ opacities,
    const int* __restrict__ final_index,
    const float* __restrict__ out_T,
    const float* __restrict__ out_T_dx,
    const float* __restrict__ out_T_dy,
    const float* __restrict__ out_T_dxy,
    const float* __restrict__ out_S_xy_cross,
    const float3* __restrict__ out_img,
    const float3* __restrict__ out_img_dx,
    const float3* __restrict__ out_img_dy,
    const float3* __restrict__ out_img_dxy,
    const float4* __restrict__ out_weights,
    const float3* __restrict__ v_out_img,
    const float3* __restrict__ v_out_img_dx,
    const float3* __restrict__ v_out_img_dy,
    const float3* __restrict__ v_out_img_dxy,
    const float* __restrict__ v_out_T,
    const float* __restrict__ v_out_T_dx,
    const float* __restrict__ v_out_T_dy,
    const float* __restrict__ v_out_T_dxy,
    float2* __restrict__ v_xy,
    float2* __restrict__ v_xy_abs,
    float3* __restrict__ v_conic,
    float3* __restrict__ v_rgb,
    float* __restrict__ v_opacity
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
    final_index += image_id * pixels_per_image;
    v_out_img += image_id * pixels_per_image;
    if constexpr (WITH_UPSCALE_GRADS) {
        v_out_img_dx += image_id * pixels_per_image;
        v_out_img_dy += image_id * pixels_per_image;
        v_out_img_dxy += image_id * pixels_per_image;
    }
    if constexpr (WITH_T) {
        out_T += image_id * pixels_per_image;
        v_out_T += image_id * pixels_per_image;
        if constexpr (WITH_UPSCALE_GRADS) {
            out_T_dx += image_id * pixels_per_image;
            out_T_dy += image_id * pixels_per_image;
            out_T_dxy += image_id * pixels_per_image;
            out_S_xy_cross += image_id * pixels_per_image;
            v_out_T_dx += image_id * pixels_per_image;
            v_out_T_dy += image_id * pixels_per_image;
            v_out_T_dxy += image_id * pixels_per_image;
        }
    }
    if constexpr (WITH_NORM) {
        out_img += image_id * pixels_per_image;
        out_weights += image_id * pixels_per_image;
        if constexpr (WITH_UPSCALE_GRADS) {
            out_img_dx += image_id * pixels_per_image;
            out_img_dy += image_id * pixels_per_image;
            out_img_dxy += image_id * pixels_per_image;
        }
    }

    const float px = (float)j + 0.5;
    const float py = (float)i + 0.5;
    const int32_t pix_id = min(i * img_size.x + j, img_size.x * img_size.y - 1);

    const bool inside = (i < img_size.y && j < img_size.x);
    const int bin_final = inside ? final_index[pix_id] : 0;

    // which gaussians to look through in this tile (prefix sum format)
    const int32_t range_start = tile_offsets[tile_id];
    const bool is_last_tile = (image_id == num_images - 1) && (tile_id == (int32_t)num_tiles_per_image - 1);
    const int32_t range_end = is_last_tile ? n_isects : tile_offsets[tile_id + 1];
    const int2 range = {range_start, range_end};
    const int block_size = block.size();
    const int num_batches = (range.y - range.x + block_size - 1) / block_size;

    __shared__ int32_t id_batch[MAX_BLOCK_SIZE];
    __shared__ SplatParams splat_batch[MAX_BLOCK_SIZE];

    const PixelCotangents pix = load_pixel_cotangents<WITH_T, WITH_UPSCALE_GRADS, WITH_NORM>(
        pix_id, norm_eps,
        out_T, out_T_dx, out_T_dy, out_T_dxy, out_S_xy_cross,
        out_img, out_img_dx, out_img_dy, out_img_dxy, out_weights,
        v_out_img, v_out_img_dx, v_out_img_dy, v_out_img_dxy,
        v_out_T, v_out_T_dx, v_out_T_dy, v_out_T_dxy
    );
    const bool need_rgb = v_rgb != nullptr;
    const bool need_xy = v_xy || v_xy_abs;
    const bool need_opacity = v_opacity != nullptr;

    const int tr = block.thread_rank();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    const int warp_bin_final = cg::reduce(warp, bin_final, cg::greater<int>());

    for (int b = 0; b < num_batches; ++b) {
        block.sync();

        const int batch_end = range.y - 1 - block_size * b;
        int batch_size = min(block_size, batch_end + 1 - range.x);
        const int idx = batch_end - tr;
        if (idx >= range.x) {
            int32_t g_id = gaussian_ids_grouped[idx];
            id_batch[tr] = g_id;
            splat_batch[tr] = load_splat_params(g_id, extras, xys, conics, rgbs, opacities);
        }
        block.sync();

        for (int t = max(0, batch_end - warp_bin_final); t < batch_size; ++t) {
            int valid = inside;
            if (batch_end - t > bin_final) {
                valid = 0;
            }
            float alpha;
            float2 d;
            float vis;
            if (valid) {
                valid = splat_alpha_at_pixel(px, py, splat_batch[t], d, vis, alpha);
            }
            if (!warp.any(valid)) {
                continue;
            }
            // v_rgb / v_xy / v_xy_abs / v_opacity may be nullptr (gradient not requested):
            // their per-pixel math, warp reductions and atomics are skipped
            SplatGrads grads = {};
            float2 v_xy_abs_local = {0.f, 0.f};

            if (valid) {
                grads = splat_pixel_vjp<WITH_T, WITH_UPSCALE_GRADS, WITH_NORM>(
                    splat_batch[t], d, vis, alpha, pix, need_rgb, need_xy, need_opacity
                );

                if (v_xy_abs) {
                    v_xy_abs_local = {fabsf(grads.v_xy.x), fabsf(grads.v_xy.y)};
                }
            }
            if (v_rgb) {
                warpSum3(grads.v_rgb, warp);
            }
            warpSum3(grads.v_conic, warp);
            if (v_xy) {
                warpSum2(grads.v_xy, warp);
            }
            if (v_xy_abs) {
                warpSum2(v_xy_abs_local, warp);
            }
            if (v_opacity) {
                warpSum(grads.v_opacity, warp);
            }
            if (warp.thread_rank() == 0) {
                atomic_add_splat_grads(
                    id_batch[t], splat_batch[t], grads, v_xy_abs_local, extras,
                    v_xy, v_xy_abs, v_conic, v_rgb, v_opacity
                );
            }
        }
    }
}

// Per-splat variant of rasterize_backward_kernel_unified: same launch layout and arguments
// (final_index is not used: the alpha test alone selects the contributing pairs).
//   phase 1: thread = pixel of the tile, stores its cotangents in shared memory;
//   phase 2: thread = splat of the tile, sums the contributions of the tile pixels inside the
//            splat footprint in registers, one set of atomics per (splat, tile).
// Relies on the unsorted weighted sum: a (splat, pixel) contribution depends only on the splat
// and on the per-pixel constants, not on the other splats of the pixel.
template<bool WITH_T, bool WITH_UPSCALE_GRADS, bool WITH_NORM>
__global__ void rasterize_backward_per_splat_kernel(
    const uint32_t num_images,
    const uint32_t num_tiles_per_image,
    const uint32_t tile_size,
    const uint32_t n_isects,
    const dim3 tile_bounds,
    const dim3 img_size,
    const unsigned extras,
    const float norm_eps,
    const int32_t* __restrict__ gaussian_ids_grouped,
    const int32_t* __restrict__ tile_offsets,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float3* __restrict__ rgbs,
    const float* __restrict__ opacities,
    const int* __restrict__ final_index,
    const float* __restrict__ out_T,
    const float* __restrict__ out_T_dx,
    const float* __restrict__ out_T_dy,
    const float* __restrict__ out_T_dxy,
    const float* __restrict__ out_S_xy_cross,
    const float3* __restrict__ out_img,
    const float3* __restrict__ out_img_dx,
    const float3* __restrict__ out_img_dy,
    const float3* __restrict__ out_img_dxy,
    const float4* __restrict__ out_weights,
    const float3* __restrict__ v_out_img,
    const float3* __restrict__ v_out_img_dx,
    const float3* __restrict__ v_out_img_dy,
    const float3* __restrict__ v_out_img_dxy,
    const float* __restrict__ v_out_T,
    const float* __restrict__ v_out_T_dx,
    const float* __restrict__ v_out_T_dy,
    const float* __restrict__ v_out_T_dxy,
    float2* __restrict__ v_xy,
    float2* __restrict__ v_xy_abs,
    float3* __restrict__ v_conic,
    float3* __restrict__ v_rgb,
    float* __restrict__ v_opacity
) {
    auto block = cg::this_thread_block();
    const uint32_t image_id = block.group_index().x;
    const int32_t tile_id = block.group_index().y * tile_bounds.x + block.group_index().z;
    const int tile_px = tile_size;
    // tile pixels inside the image: [tile_x0, tile_x1) x [tile_y0, tile_y1)
    const int tile_y0 = block.group_index().y * tile_px;
    const int tile_x0 = block.group_index().z * tile_px;
    const int tile_y1 = min(tile_y0 + tile_px, (int)img_size.y);
    const int tile_x1 = min(tile_x0 + tile_px, (int)img_size.x);

    // which gaussians to look through in this tile (prefix sum format)
    tile_offsets += image_id * num_tiles_per_image;
    const int32_t range_start = tile_offsets[tile_id];
    const bool is_last_tile = (image_id == num_images - 1) && (tile_id == (int32_t)num_tiles_per_image - 1);
    const int32_t range_end = is_last_tile ? n_isects : tile_offsets[tile_id + 1];
    if (range_start >= range_end) {
        return;
    }

    // pixel cotangents of the tile, slot = row_in_tile * tile_size + col_in_tile;
    // only the groups of this instantiation take space
    __shared__ float3 pix_v_out[MAX_BLOCK_SIZE];
    __shared__ PixelUpscaleCotangents pix_up[WITH_UPSCALE_GRADS ? MAX_BLOCK_SIZE : 1];
    __shared__ PixelTCotangents pix_tm[WITH_T ? MAX_BLOCK_SIZE : 1];
    __shared__ PixelNormCotangents pix_norm[WITH_NORM ? MAX_BLOCK_SIZE : 1];

    // phase 1: thread = pixel
    {
        const int i = tile_y0 + (int)block.thread_index().y;
        const int j = tile_x0 + (int)block.thread_index().x;
        if (i < tile_y1 && j < tile_x1) {
            // buffers are not offset per image: the pixel index is global
            const uint32_t pix_id = image_id * (img_size.x * img_size.y) + i * img_size.x + j;
            const PixelCotangents pix = load_pixel_cotangents<WITH_T, WITH_UPSCALE_GRADS, WITH_NORM>(
                pix_id, norm_eps,
                out_T, out_T_dx, out_T_dy, out_T_dxy, out_S_xy_cross,
                out_img, out_img_dx, out_img_dy, out_img_dxy, out_weights,
                v_out_img, v_out_img_dx, v_out_img_dy, v_out_img_dxy,
                v_out_T, v_out_T_dx, v_out_T_dy, v_out_T_dxy
            );
            const int slot = (i - tile_y0) * tile_px + (j - tile_x0);
            pix_v_out[slot] = pix.v_out;
            if constexpr (WITH_UPSCALE_GRADS) {
                pix_up[slot] = pix.up;
            }
            if constexpr (WITH_T) {
                pix_tm[slot] = pix.tm;
            }
            if constexpr (WITH_NORM) {
                pix_norm[slot] = pix.norm;
            }
        }
    }
    block.sync();

    // phase 2: thread = splat
    const int tr = block.thread_rank();
    const int block_size = block.size();
    const bool need_rgb = v_rgb != nullptr;
    const bool need_xy = v_xy || v_xy_abs;
    const bool need_opacity = v_opacity != nullptr;
    // px added on each side of the analytic footprint bounds
    constexpr float kFootprintMargin = 1.f;

    for (int idx = range_start + tr; idx < range_end; idx += block_size) {
        const int32_t g_id = gaussian_ids_grouped[idx];
        const SplatParams splat = load_splat_params(g_id, extras, xys, conics, rgbs, opacities);
        // sigma >= 0 > log_alpha_thresh: no pixel passes the alpha test
        if (splat.log_alpha_thresh < 0.f) {
            continue;
        }

        // Conservative bounds of the footprint {sigma <= L}, L = log_alpha_thresh, inside the tile.
        // The footprint is the ellipse a d_x^2 + 2 b d_x d_y + c d_y^2 <= 2 L, d = mu - p:
        //   rows:            |d_y| <= sqrt(2 L a / det)
        //   pixels of a row: |p_x - (mu_x + b d_y / a)| <= sqrt(2 L a - det d_y^2) / a
        // The bounds only limit the loops: splat_alpha_at_pixel repeats the exact test of the
        // forward pass. Conics that do not describe an ellipse fall back to the whole tile.
        const float c_a = splat.conic.x, c_b = splat.conic.y, c_c = splat.conic.z;
        // det by Kahan's fma scheme: plain a * c - b * b cancels for elongated rotated splats
        const float c_bb = c_b * c_b;
        const float det = fmaf(c_a, c_c, -c_bb) + fmaf(-c_b, c_b, c_bb);
        const float two_L_a = 2.f * splat.log_alpha_thresh * c_a;
        const bool is_ellipse = c_a > 0.f && det > 0.f && two_L_a >= 0.f;

        // fmaxf / fminf order: NaN and inf bounds resolve to the tile bounds
        int y_first = tile_y0, y_last = tile_y1 - 1;
        if (is_ellipse) {
            const float half_h = sqrtf(two_L_a / det) + kFootprintMargin;
            y_first = (int)ceilf(fminf(fmaxf(splat.xy.y - half_h - 0.5f, (float)tile_y0), (float)tile_y1));
            y_last = (int)floorf(fmaxf(fminf(splat.xy.y + half_h - 0.5f, (float)(tile_y1 - 1)), (float)(tile_y0 - 1)));
        }

        SplatGrads acc = {};
        float2 acc_xy_abs = {0.f, 0.f};
        bool any_valid = false;
        for (int i = y_first; i <= y_last; ++i) {
            const float py = (float)i + 0.5f;
            int x_first = tile_x0, x_last = tile_x1 - 1;
            if (is_ellipse) {
                const float d_y = splat.xy.y - py;
                const float half_w = sqrtf(fmaxf(two_L_a - det * d_y * d_y, 0.f)) / c_a + kFootprintMargin;
                const float x_mid = splat.xy.x + c_b * d_y / c_a;
                x_first = (int)ceilf(fminf(fmaxf(x_mid - half_w - 0.5f, (float)tile_x0), (float)tile_x1));
                x_last = (int)floorf(fmaxf(fminf(x_mid + half_w - 0.5f, (float)(tile_x1 - 1)), (float)(tile_x0 - 1)));
            }
            const int row_slot = (i - tile_y0) * tile_px - tile_x0;
            for (int j = x_first; j <= x_last; ++j) {
                float2 d;
                float vis, alpha;
                if (!splat_alpha_at_pixel((float)j + 0.5f, py, splat, d, vis, alpha)) {
                    continue;
                }
                // pixel cotangents are read only for the pairs that pass the alpha test
                const int slot = row_slot + j;
                PixelCotangents pix = {};
                pix.v_out = pix_v_out[slot];
                if constexpr (WITH_UPSCALE_GRADS) {
                    pix.up = pix_up[slot];
                }
                if constexpr (WITH_T) {
                    pix.tm = pix_tm[slot];
                }
                if constexpr (WITH_NORM) {
                    pix.norm = pix_norm[slot];
                }
                const SplatGrads grads = splat_pixel_vjp<WITH_T, WITH_UPSCALE_GRADS, WITH_NORM>(
                    splat, d, vis, alpha, pix, need_rgb, need_xy, need_opacity
                );
                acc.v_rgb += grads.v_rgb;
                acc.v_conic += grads.v_conic;
                acc.v_xy += grads.v_xy;
                acc.v_opacity += grads.v_opacity;
                // v_xy_abs: sum of absolute per-pixel contributions
                acc_xy_abs.x += fabsf(grads.v_xy.x);
                acc_xy_abs.y += fabsf(grads.v_xy.y);
                any_valid = true;
            }
        }

        if (any_valid) {
            atomic_add_splat_grads(
                g_id, splat, acc, acc_xy_abs, extras,
                v_xy, v_xy_abs, v_conic, v_rgb, v_opacity
            );
        }
    }
}

#define INSTANTIATE_RASTERIZE_BWD(KERNEL, WITH_T, WITH_UPSCALE, WITH_NORM) \
template __global__ void KERNEL<WITH_T, WITH_UPSCALE, WITH_NORM>( \
    const uint32_t, const uint32_t, const uint32_t, const uint32_t, const dim3, const dim3, \
    const unsigned, const float, \
    const int32_t* __restrict__, const int32_t* __restrict__, \
    const float2* __restrict__, const float3* __restrict__, const float3* __restrict__, const float* __restrict__, \
    const int* __restrict__, \
    const float* __restrict__, const float* __restrict__, const float* __restrict__, const float* __restrict__, \
    const float* __restrict__, \
    const float3* __restrict__, const float3* __restrict__, const float3* __restrict__, const float3* __restrict__, \
    const float4* __restrict__, \
    const float3* __restrict__, const float3* __restrict__, const float3* __restrict__, const float3* __restrict__, \
    const float* __restrict__, const float* __restrict__, const float* __restrict__, const float* __restrict__, \
    float2* __restrict__, float2* __restrict__, float3* __restrict__, float3* __restrict__, float* __restrict__);
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_kernel_unified, false, false, false)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_kernel_unified, true, false, false)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_kernel_unified, false, true, false)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_kernel_unified, true, true, false)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_kernel_unified, false, false, true)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_kernel_unified, false, true, true)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_per_splat_kernel, false, false, false)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_per_splat_kernel, true, false, false)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_per_splat_kernel, false, true, false)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_per_splat_kernel, true, true, false)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_per_splat_kernel, false, false, true)
INSTANTIATE_RASTERIZE_BWD(rasterize_backward_per_splat_kernel, false, true, true)
#undef INSTANTIATE_RASTERIZE_BWD
