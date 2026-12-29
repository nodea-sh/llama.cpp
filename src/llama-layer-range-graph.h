#pragma once

#include "llama-graph.h"

#include <vector>

// Keeps only the part of a graph that belongs to the layer range: build the graph with `params`, then apply
struct llama_layer_range_cut {
    llama_layer_range_cut(const llama_hparams & hparams, const llm_graph_params & params);

    void apply(llm_graph_result & res) const;

    const llama_hparams &      hparams;
    llm_graph_params           params;
    std::vector<ggml_tensor *> outputs; // of each layer
};
