#include "common.h"
#include "engine.h"

using namespace engram;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Engram Embedding Offload Engine";

    py::class_<EngramEmbeddingEngine>(m, "EngramEmbeddingEngine")
        .def(py::init<std::vector<int64_t>, int64_t,
                       int64_t, int64_t, int64_t, int64_t, bool, int64_t,
                       torch::ScalarType>(),
             py::arg("layer_ids"),
             py::arg("num_rows_per_layer"),
             py::arg("row_dim") = 64,
             py::arg("num_heads") = 16,
             py::arg("num_threads") = 8,
             py::arg("device_id") = 0,
             py::arg("use_huge_pages") = false,
             py::arg("pinned_buf_mb") = 16,
             py::arg("dtype") = torch::kFloat16,
             "Create a multi-layer EngramEmbeddingEngine.")
        .def("load_table",
             &EngramEmbeddingEngine::load_table,
             py::arg("layer_id"),
             py::arg("data"),
             "Load embedding weights for a layer. data: [num_rows, row_dim] CPU FP16.")
        .def("setup_hot_cache",
             &EngramEmbeddingEngine::setup_hot_cache,
             py::arg("hot_row_ids"),
             "Load static hot cache. hot_row_ids: 1D CPU int64 of global row IDs.")
        .def("rebuild_hot_cache",
             &EngramEmbeddingEngine::rebuild_hot_cache,
             py::arg("hot_row_ids"),
             "Rebuild hot cache with new hot rows (e.g. after distribution drift).")
        .def("hot_cache_miss_rate",
             &EngramEmbeddingEngine::hot_cache_miss_rate,
             "Get current miss rate of hot cache.")
        .def("hot_cache_should_rebuild",
             &EngramEmbeddingEngine::hot_cache_should_rebuild,
             py::arg("threshold") = 0.15f,
             "Check if miss rate exceeds threshold.")
        .def("reset_hot_cache_stats",
             &EngramEmbeddingEngine::reset_hot_cache_stats,
             "Reset miss rate counters.")
        .def("gather",
             &EngramEmbeddingEngine::gather,
             py::arg("layer_id"),
             py::arg("hash_ids"),
             "Synchronous gather. hash_ids: [num_tokens, num_heads] CPU int64.\n"
             "Returns: [num_tokens, num_heads, row_dim] CUDA FP16.")
        .def("prefetch_async",
             &EngramEmbeddingEngine::prefetch_async,
             py::arg("layer_id"),
             py::arg("hash_ids"),
             py::arg("gpu_output"),
             "Async prefetch for a layer into existing GPU tensor.")
        .def("wait",
             &EngramEmbeddingEngine::wait,
             "Wait for all pending prefetch_async to complete.")
        .def("wait_one",
             &EngramEmbeddingEngine::wait_one,
             "Wait for the next prefetch_async to complete (in submission order).")
        .def("gather_decode",
             &EngramEmbeddingEngine::gather_decode,
             py::arg("layer_id"),
             py::arg("hash_ids"),
             py::arg("gpu_output"),
             "Decode fast path: 1 sync, no chunking. hash_ids: [num_tokens, num_heads] CPU int64.")
        .def("get_layer_offset",
             &EngramEmbeddingEngine::get_layer_offset,
             py::arg("layer_id"),
             "Get global row offset for a layer.");
}
