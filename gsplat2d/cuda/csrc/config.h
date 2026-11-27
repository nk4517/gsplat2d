#define MAX_BLOCK_SIZE ( 16 * 16 )
#define N_THREADS 256

#define MAX_REGISTER_CHANNELS 3

#define CUDA_CALL(x)                                                           \
    do {                                                                       \
        if ((x) != cudaSuccess) {                                              \
            printf(                                                            \
                "Error at %s:%d - %s\n",                                       \
                __FILE__,                                                      \
                __LINE__,                                                      \
                cudaGetErrorString(cudaGetLastError())                         \
            );                                                                 \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

enum RasterizeExtras : unsigned {
    EXTRAS_NONE = 0,
    EXTRAS_RASTERIZE_T = 1 << 0,           // compute transmittance T
    EXTRAS_RASTERIZE_UPSCALE_GRADS = 1 << 1,  // compute derivatives for upscale
    EXTRAS_RASTERIZE_XY_ABS = 1 << 2,      // compute v_xy_abs for regularization
    EXTRAS_SOFTPLUS_CHOLESKY_DIAG = 1 << 3,  // cholesky input is pre-softplus: kernels apply softplus to L11, L22
    EXTRAS_FOR_DOWNSCALE = 1 << 4,  // use larger snugbox extent for downscale blend
    EXTRAS_SIGMOID_COLORS_OPACITIES = 1 << 5,  // colors and opacities inputs are logits: kernels apply sigmoid
    EXTRAS_SKIP_V_XY = 1 << 6,     // rasterize backward: do not compute v_xy
    EXTRAS_SKIP_V_COLORS = 1 << 7, // rasterize backward: do not compute v_colors
    EXTRAS_SKIP_V_OPACITY = 1 << 8, // rasterize backward: do not compute v_opacity
    // out_img = (sum(alpha_i * c_i) + norm_eps * norm_background) / (sum(alpha_i) + norm_eps),
    // dx/dy/dxy - derivatives of this quotient; not combinable with EXTRAS_RASTERIZE_T
    EXTRAS_NORMALIZE_WEIGHTS = 1 << 9
};
