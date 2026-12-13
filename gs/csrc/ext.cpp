#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> rasterize_forward(torch::Tensor means2d, torch::Tensor conics,
                                             torch::Tensor colors, torch::Tensor opacities,
                                             torch::Tensor depths, torch::Tensor radii,
                                             torch::Tensor background, int64_t width,
                                             int64_t height);
std::vector<torch::Tensor> rasterize_backward(torch::Tensor means2d, torch::Tensor conics,
                                              torch::Tensor colors, torch::Tensor opacities,
                                              torch::Tensor background, torch::Tensor ranges,
                                              torch::Tensor point_list, torch::Tensor final_T,
                                              torch::Tensor n_contrib, torch::Tensor grad_color,
                                              torch::Tensor grad_alpha);

std::vector<torch::Tensor> project_forward(torch::Tensor means, torch::Tensor scales,
                                           torch::Tensor quats, torch::Tensor sh,
                                           torch::Tensor viewmat, double fx, double fy, double cx,
                                           double cy, int64_t width, int64_t height,
                                           int64_t degree);
std::vector<torch::Tensor> project_backward(torch::Tensor means, torch::Tensor scales,
                                            torch::Tensor quats, torch::Tensor sh,
                                            torch::Tensor viewmat, double fx, double fy, double cx,
                                            double cy, int64_t width, int64_t height,
                                            int64_t degree, torch::Tensor radii,
                                            torch::Tensor colors, torch::Tensor g_means2d,
                                            torch::Tensor g_conics, torch::Tensor g_colors);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rasterize_forward", &rasterize_forward, "Tile-based Gaussian rasterization (forward)");
    m.def("project_forward", &project_forward, "EWA projection + SH colour (forward)");
    m.def("project_backward", &project_backward, "EWA projection + SH colour (backward)");
    m.def("rasterize_backward", &rasterize_backward, "Tile-based Gaussian rasterization (backward)");
}
