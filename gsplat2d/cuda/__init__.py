from typing import Callable


def _make_lazy_cuda_func(name: str) -> Callable:
    def call_cuda(*args, **kwargs):
        # pylint: disable=import-outside-toplevel
        from ._backend import _C

        return getattr(_C, name)(*args, **kwargs)

    return call_cuda


rasterize_forward = _make_lazy_cuda_func("rasterize_forward")
rasterize_backward = _make_lazy_cuda_func("rasterize_backward")
rasterize_forward_downscale_blend = _make_lazy_cuda_func("rasterize_forward_downscale_blend")
compute_cov2d_bounds = _make_lazy_cuda_func("compute_cov2d_bounds")
project_gaussians_forward = _make_lazy_cuda_func("project_gaussians_forward")
project_gaussians_backward = _make_lazy_cuda_func("project_gaussians_backward")
map_gaussian_to_intersects = _make_lazy_cuda_func("map_gaussian_to_intersects")
get_tile_bin_edges = _make_lazy_cuda_func("get_tile_bin_edges")
bin_and_group_gaussians_fused = _make_lazy_cuda_func("bin_and_group_gaussians_fused")

project_gaussians_forward_cholesky = _make_lazy_cuda_func("project_gaussians_forward_cholesky")
project_gaussians_backward_cholesky = _make_lazy_cuda_func("project_gaussians_backward_cholesky")
