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
    EXTRAS_RAW_CHOLESKY = 1 << 3,  // apply softplus to L11,L22 inside CUDA kernels
    EXTRAS_FOR_DOWNSCALE = 1 << 4,  // use larger snugbox extent for downscale blend
    EXTRAS_RAW_RGBA = 1 << 5       // apply sigmoid to colors inside CUDA kernels
};
