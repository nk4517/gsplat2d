#include "bindings.h"
#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rasterize_forward", &rasterize_forward_tensor);
    m.def("rasterize_backward", &rasterize_backward_tensor);
    m.def("rasterize_forward_downscale_blend", &rasterize_forward_downscale_blend_tensor);
    m.def("project_gaussians_forward", &project_gaussians_forward_tensor);
    m.def("project_gaussians_backward", &project_gaussians_backward_tensor);
    m.def("project_gaussians_forward_cholesky", &project_gaussians_forward_cholesky_tensor,
          py::arg("num_points"), py::arg("cholesky"), py::arg("means2d"),
          py::arg("opacities"), py::arg("img_height"), py::arg("img_width"),
          py::arg("block_width"), py::arg("extras") = 0);
    m.def("project_gaussians_backward_cholesky", &project_gaussians_backward_cholesky_tensor,
          py::arg("num_points"), py::arg("extent"), py::arg("cholesky"),
          py::arg("conics"), py::arg("v_xy"), py::arg("v_conic"),
          py::arg("extras") = 0);
    
    m.def("compute_cov2d_bounds", &compute_cov2d_bounds_tensor);
    m.def("map_gaussian_to_intersects", &map_gaussian_to_intersects_tensor);
    m.def("get_tile_bin_edges", &get_tile_bin_edges_tensor);
    m.def("bin_and_group_gaussians_fused", &bin_and_group_gaussians_fused_tensor);
}
