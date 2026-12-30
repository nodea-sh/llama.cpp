#pragma once

#include "ggml-cpp.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>

struct ggml_tensor;
struct llama_hparams;
struct llama_model_loader;
struct llama_ubatch;
struct LLM_TN_IMPL;
class  llm_graph_result;

// Load only layers [start, end) of a model, renumbered from 0.
// Set with the string metadata override "layer_range" = "start:end"; end 0 means the last layer.
//
// The graph is the one the model builds, cut at the outputs ("l_out") of the layers on both sides of the range.
// A range that does not start at 0 keeps the first layer of the model in front, without its weights: its output stands
// for the output of the layer before the range, and what the model reads from layer 0 stays right.
struct llama_layer_range {
    uint32_t start   = 0;
    uint32_t end     = 0;
    uint32_t n_whole = 0; // layers in the whole model, 0 when no range is set

    bool     active()  const { return n_whole > 0; }
    bool     is_head() const { return start == 0; }
    bool     is_tail() const { return end == n_whole; }
    bool     is_outside(uint32_t il) const { return !is_head() && il == 0; } // the extra layer
    uint32_t n_extra() const { return is_head() ? 0 : 1; }
};

// read the range and keep only its layers in the hparams. The range that is loaded goes to the model metadata "layer_range"
void llama_layer_range_apply(llama_model_loader & ml, llama_hparams & hparams, std::unordered_map<std::string, std::string> & meta);

// whether the range holds this tensor
bool llama_layer_range_holds(llama_model_loader & ml, const llama_layer_range & range, const LLM_TN_IMPL & tn, int flags);

// the tensor with the layer index it has in the file
LLM_TN_IMPL llama_layer_range_file_tn(const llama_layer_range & range, const LLM_TN_IMPL & tn);

// throws when the file has a tensor of the range that the model did not ask for
void llama_layer_range_check_unused(const llama_model_loader & ml, const llama_layer_range & range);

// a tensor the range does not hold: it has a shape, to build the graph, but never memory
ggml_tensor * llama_layer_range_absent_tensor(llama_model_loader & ml, const llama_layer_range & range, ggml_context_ptr & ctx,
        const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);
