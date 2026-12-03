// The CPU side of qvb8r on its own (no GPU toolkit): encoder, histograms, cut points, embedding rows.
#include <torch/extension.h>
#include <vector>

torch::Tensor embed_rows(torch::Tensor rows, torch::Tensor words, torch::Tensor off, torch::Tensor states,
    torch::Tensor tiles, torch::Tensor tab, torch::Tensor inv_perm, torch::Tensor row_tile, torch::Tensor mn,
    torch::Tensor ts, torch::Tensor drow, torch::Tensor esc_ptr, torch::Tensor esc_col, torch::Tensor esc_val, int64_t P);
std::vector<torch::Tensor> encode(torch::Tensor sym, torch::Tensor tiles, torch::Tensor F, torch::Tensor C);
torch::Tensor row_hist(torch::Tensor sym, int64_t N);
std::vector<torch::Tensor> cut_points(torch::Tensor words, torch::Tensor off, torch::Tensor states, torch::Tensor tiles,
    torch::Tensor tab, torch::Tensor stop_tile, torch::Tensor stop_pair);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("embed_rows", &embed_rows, "CPU embedding rows");
    m.def("encode", &encode, "CPU rANS encoder (codec.encode_tensor)");
    m.def("row_hist", &row_hist, "CPU per-row symbol histograms (codec)");
    m.def("cut_points", &cut_points, "decoder states at cut positions");
}
