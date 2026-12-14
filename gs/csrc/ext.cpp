#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> rasterize_forward(torch::Tensor means2d, torch::Tensor conics,
                                             torch::Tensor colors, torch::Tensor opacities,
                                             torch::Tensor depths, torch::Tensor radii,
                                             torch::Tensor extent, torch::Tensor background,
                                             int64_t width, int64_t height, double alpha_max,
                                             double alpha_min, double t_min,
                                             int64_t ucc_mode, int64_t ucc_seed);
std::vector<torch::Tensor> rasterize_backward(torch::Tensor means2d, torch::Tensor conics,
                                              torch::Tensor colors, torch::Tensor opacities,
                                              torch::Tensor background, torch::Tensor ranges,
                                              torch::Tensor point_list, torch::Tensor final_T,
                                              torch::Tensor n_contrib, torch::Tensor grad_color,
                                              torch::Tensor grad_alpha, double alpha_max,
                                              double alpha_min, double t_min,
                                              int64_t ucc_mode, int64_t ucc_seed,
                                              torch::Tensor means2d_abs);

std::vector<torch::Tensor> project_forward(torch::Tensor means, torch::Tensor scales,
                                           torch::Tensor quats, torch::Tensor sh0,
                                           torch::Tensor shN, torch::Tensor viewmat, double fx,
                                           double fy, double cx, double cy, int64_t width,
                                           int64_t height, int64_t degree,
                                           torch::Tensor opacities, int64_t bbox_mode,
                                           double bound_sigma);
std::vector<torch::Tensor> project_backward(torch::Tensor means, torch::Tensor scales,
                                            torch::Tensor quats, torch::Tensor sh0,
                                            torch::Tensor shN, torch::Tensor viewmat, double fx, double fy, double cx,
                                            double cy, int64_t width, int64_t height,
                                            int64_t degree, torch::Tensor radii,
                                            torch::Tensor colors, torch::Tensor g_means2d,
                                            torch::Tensor g_conics, torch::Tensor g_colors);

std::vector<torch::Tensor> ssim_forward(torch::Tensor x, torch::Tensor y, bool need_grad);
torch::Tensor ssim_backward(torch::Tensor x, torch::Tensor y, torch::Tensor P, torch::Tensor Q,
                            torch::Tensor Rm, torch::Tensor grad_mean);

void selective_adam_step(torch::Tensor param, torch::Tensor grad, torch::Tensor exp_avg,
                         torch::Tensor exp_avg_sq, torch::Tensor visible, double lr, double b1,
                         double b2, double eps, int64_t step);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rasterize_forward", &rasterize_forward, "Tile-based Gaussian rasterization (forward)");
    m.def("project_forward", &project_forward, "EWA projection + SH colour (forward)");
    m.def("project_backward", &project_backward, "EWA projection + SH colour (backward)");
    m.def("selective_adam_step", &selective_adam_step, "Adam step on visible Gaussians only");
    m.def("ssim_forward", &ssim_forward, "Fused SSIM map (+ backward terms)");
    m.def("ssim_backward", &ssim_backward, "Fused SSIM backward");
    m.def("rasterize_backward", &rasterize_backward, "Tile-based Gaussian rasterization (backward)");
}
