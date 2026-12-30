#include "llama-layer-range.h"
#include "llama-layer-range-graph.h"

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

// archs with a result that depends on the layer number or on the number of layers, or that use a layer more than once:
// the cut itself does not detect these. test-layer-range shows which archs work
static const std::vector<llm_arch> unsupported_archs = {
    LLM_ARCH_BEAM,
    LLM_ARCH_COGVLM,
    LLM_ARCH_DEEPSEEK41,
    LLM_ARCH_ERNIE4_5_MOE,
    LLM_ARCH_HRM_TEXT,
    LLM_ARCH_HY_V4_FLASH,
    LLM_ARCH_LIMITE,
    LLM_ARCH_LLAMA4,
    LLM_ARCH_METIS16,
    LLM_ARCH_MINICPM3,
    LLM_ARCH_MINIMAX_01,
    LLM_ARCH_NANBEIGE,
};

// every lookup of a tensor by name must find the layer that the range numbers so, also those in the code of an arch
static void renumber_tensors(llama_model_loader & ml, const llama_layer_range & range) {
    decltype(ml.weights_map) kept;
    decltype(ml.weights_map) outside; // the extra layer
    for (const auto & it : ml.weights_map) {
        uint32_t il = 0;
        int      n  = 0;
        if (std::sscanf(it.first.c_str(), "blk.%u%n.", &il, &n) != 1) {
            kept.insert(it);
            continue;
        }
        const std::string rest = it.first.substr(n);
        if (il >= range.start && il < range.end) {
            const std::string name = "blk." + std::to_string(il - range.start + range.n_extra()) + rest;
            ggml_set_name(it.second.tensor, name.c_str()); // the loaded tensor takes its name from here
            kept.emplace(name, it.second);
        }
        // a file that holds only the range has no first layer. The layers of the range tell which tensors the model has
        if (!range.is_head() && (il == 0 || il >= range.start) && il < range.end) {
            outside.emplace("blk.0" + rest, it.second);
        }
    }
    kept.insert(outside.begin(), outside.end());
    ml.weights_map = std::move(kept);
}

void llama_layer_range_apply(llama_model_loader & ml, llama_hparams & hparams, std::unordered_map<std::string, std::string> & meta) {
    std::string value;
    if (!ml.get_key(std::string("layer_range"), value, false)) {
        return;
    }
    uint32_t start = 0;
    uint32_t end   = 0;
    if (std::sscanf(value.c_str(), "%u:%u", &start, &end) != 2) {
        throw std::runtime_error(format("invalid layer range '%s'", value.c_str()));
    }

    if (std::find(unsupported_archs.begin(), unsupported_archs.end(), ml.get_arch()) != unsupported_archs.end()) {
        throw std::runtime_error(format("layer range not supported for architecture '%s'", ml.get_arch_name().c_str()));
    }

    // NextN layers are left out. The metadata gives their number: some archs count them as normal layers when the file,
    // like that of a part, does not hold them
    uint32_t n_nextn = 0;
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, n_nextn, false);
    const uint32_t n_whole = hparams.n_layer_all - std::min(std::max(n_nextn, hparams.n_layer_nextn), hparams.n_layer_all);
    if (end == 0) {
        end = n_whole;
    }
    if (hparams.n_layer_decision > 0 || hparams.router_layer >= 0) {
        throw std::runtime_error("layer range not supported for models with decision or router layers");
    }
    if (hparams.n_embd_per_layer > 0 && hparams.ple_n_heads == 0) {
        throw std::runtime_error("layer range not supported for models with an embedding per layer");
    }
    if (start >= end || end > n_whole) {
        throw std::runtime_error(format("invalid layer range [%u, %u) for a model with %u layers", start, end, n_whole));
    }

    uint32_t hadamard = 0;
    if (ml.get_key(LLM_KV_PRISM_HADAMARD_VERSION, hadamard, false)) {
        throw std::runtime_error("layer range not supported for models with Hadamard-folded weights"); // named by layer in the metadata
    }

    // a table that some layers read with the tokens: only the first part has the tokens, so it must hold all those layers
    if (hparams.ple_n_heads > 0 && start > 0) {
        for (uint32_t il = start; il < n_whole; ++il) {
            if (hparams.is_ple(il)) {
                throw std::runtime_error(format("layer range not supported: layer %u reads a table with the tokens, so the first part must hold it", il));
            }
        }
        hparams.is_ple_impl.reset();
        hparams.ple_n_heads      = 0;
        hparams.n_embd_per_layer = 0;
    }

    const llama_layer_range range = { start, end, n_whole };
    const uint32_t          extra = range.n_extra();
    renumber_tensors(ml, range);

    const auto shift = [&](auto & arr) {
        std::copy(arr.begin() + start, arr.begin() + end, arr.begin() + extra);
    };
    for (uint32_t il = start; il < end; ++il) {
        if (hparams.kv_source_impl[il] < start || hparams.kv_source_impl[il] >= end) {
            throw std::runtime_error(format("layer %u reads the KV cache of a layer outside the range", il));
        }
        hparams.kv_source_impl[il] = hparams.kv_source_impl[il] - start + extra;
    }
    shift(hparams.kv_source_impl);
    shift(hparams.n_head_arr);
    shift(hparams.n_head_kv_arr);
    shift(hparams.n_ff_arr);
    shift(hparams.n_ff_exp_arr);
    shift(hparams.n_expert_used_arr);
    shift(hparams.rope_pattern);
    shift(hparams.is_swa_impl);
    shift(hparams.is_recr_impl);
    shift(hparams.swiglu_clamp_exp);
    shift(hparams.swiglu_clamp_shexp);
    shift(hparams.swiglu_clamp);
    shift(hparams.xielu_alpha_n);
    shift(hparams.xielu_alpha_p);
    shift(hparams.xielu_beta);
    shift(hparams.xielu_eps);
    shift(hparams.is_indexer_full_impl);
    shift(hparams.dsv4_compress_ratios);
    shift(hparams.deepstack_mapping_arr);

    if (hparams.n_layer_dense_lead > 0) {
        hparams.n_layer_dense_lead = extra + std::min(std::max(hparams.n_layer_dense_lead, start), end) - start;
    }
    hparams.n_layer_all        = end - start + extra;
    hparams.n_layer_nextn      = 0;
    hparams.layer_range        = range;
    meta["layer_range"]        = format("%u:%u", start, end);
    // between two parts goes the output of a layer, one row per token with all the streams of the layer
    const uint32_t n_embd_row = hparams.n_embd*std::max(1u, hparams.dsv4_hc_mult);
    if (start > 0) {
        hparams.n_embd_inp_impl = n_embd_row;
        hparams.n_deepstack_layers = 0;
    }
    if (end < n_whole) {
        hparams.n_embd_out_impl = n_embd_row;
    }
}

bool llama_layer_range_holds(llama_model_loader & ml, const llama_layer_range & range, const LLM_TN_IMPL & tn, int flags) {
    if (!range.active()) {
        return true;
    }
    if (tn.bid >= 0) {
        return range.is_head() || tn.bid > 0;
    }
    if (tn.tensor == LLM_TENSOR_TOKEN_EMBD) {
        return (flags & llama_model_loader::TENSOR_DUPLICATED) ? range.is_tail() : range.is_head();
    }
    if (ml.get_tensor_meta(tn.str().c_str()) == nullptr) {
        return false; // if the range needs it after all, the cut refuses the model
    }
    if (range.is_tail()) {
        return true;
    }
    // input tensors other than the embeddings are small, and some models use them at the output: both ends hold them
    return range.is_head() && llm_tensor_info_for(tn.tensor).layer == LLM_TENSOR_LAYER_INPUT;
}

void llama_layer_range_check_unused(const llama_model_loader & ml, const llama_layer_range & range) {
    if (!range.active()) {
        return;
    }
    std::unordered_set<std::string> used;
    for (const auto & it : ml.ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            used.insert(ggml_get_name(t));
        }
    }
    for (const auto & it : ml.weights_map) {
        uint32_t il = 0;
        if (std::sscanf(it.first.c_str(), "blk.%u.", &il) == 1 && !range.is_outside(il) && used.count(it.first) == 0) {
            // the whole model would not load with an unused tensor: the arch reads the number of layers
            throw std::runtime_error(format("layer range not supported: layers [%u, %u) do not use '%s'",
                range.start, range.end, it.first.c_str()));
        }
    }
}

ggml_tensor * llama_layer_range_absent_tensor(llama_model_loader & ml, ggml_context_ptr & ctx,
        const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const std::string name = tn.str();
    const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
    if ((meta == nullptr && (flags & llama_model_loader::TENSOR_NOT_REQUIRED)) || (flags & llama_model_loader::TENSOR_SKIP)) {
        return nullptr;
    }
    if (!ctx) {
        ctx.reset(ggml_init({ ggml_tensor_overhead()*(2*ml.n_tensors + 256), nullptr, true }));
    }
    ggml_tensor * t = ggml_new_tensor(ctx.get(), meta ? meta->type : GGML_TYPE_F32, ne.size(), ne.begin());
    ggml_set_name(t, name.c_str());
    return t;
}

// the hidden states of the layer before the range
class llm_graph_input_layer_range : public llm_graph_input_i {
public:
    llm_graph_input_layer_range(ggml_tensor * hidden, int64_t n_embd) : hidden(hidden), n_embd(n_embd) {}

    void set_input(const llama_ubatch * ubatch) override {
        ubatch->set_input_embd(hidden);
    }

    bool can_reuse(const llm_graph_params & params) override {
        return ggml_nelements(hidden) == n_embd*params.ubatch.n_tokens;
    }

    ggml_tensor * hidden;
    int64_t       n_embd;
};

llama_layer_range_cut::llama_layer_range_cut(const llama_hparams & hparams, const llm_graph_params & params) :
    hparams(hparams), params(params), outputs(hparams.n_layer_all) {
    if (hparams.layer_range.active()) {
        this->params.cb = [this, cb = params.cb](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
            cb(ubatch, cur, name, il);
            for (const char * output : { "l_out", "l_last", "nemotron_h_block_out" }) {
                if (il >= 0 && il < (int) outputs.size() && strcmp(name, output) == 0) {
                    outputs[il] = cur;
                }
            }
        };
    }
}

void llama_layer_range_cut::apply(llm_graph_result & res) const {
    const llama_layer_range & range = hparams.layer_range;
    if (!range.active()) {
        return;
    }
    ggml_cgraph * gf = res.get_gf();

    // the layers after the last KV store are only in the graph once the logits are
    if (res.t_logits != nullptr) {
        ggml_build_forward_expand(gf, res.t_logits);
    }

    std::vector<ggml_tensor *> nodes(ggml_graph_nodes(gf), ggml_graph_nodes(gf) + ggml_graph_n_nodes(gf));
    const auto find = [&](uint32_t il) {
        const auto it = std::find(nodes.begin(), nodes.end(), outputs[il]);
        if (it == nodes.end()) {
            throw std::runtime_error(format("layer range not supported: the graph does not name the output of layer %u", il));
        }
        return it;
    };

    // expanding a node marks it to be computed, but a graph can hold branches that are not
    std::vector<std::pair<ggml_tensor *, int32_t>> flags;
    for (ggml_tensor * t : nodes) {
        flags.emplace_back(t, t->flags);
    }

    if (!range.is_tail()) {
        const auto it = find(hparams.n_layer_all - 1);
        // some models give this name to a tensor inside the layer too
        const std::string name = format("l_out-%u", hparams.n_layer_all - 1);
        for (ggml_tensor * t : nodes) {
            if (name == t->name) {
                ggml_set_name(t, "");
            }
        }
        ggml_tensor * out = *it;
        nodes.erase(it + 1, nodes.end());
        const int64_t n_embd_row = hparams.n_embd_out();
        if (ggml_nelements(out) != n_embd_row*params.ubatch.n_tokens) {
            throw std::runtime_error(format("layer range not supported: '%s' is not a plain hidden state", out->name));
        }
        if (out->ne[0] != n_embd_row) {
            out = ggml_reshape_2d(res.get_ctx(), out, n_embd_row, params.ubatch.n_tokens);
            nodes.push_back(out);
            flags.emplace_back(out, out->flags | GGML_TENSOR_FLAG_COMPUTE);
        }
        ggml_set_name(out, name.c_str());
        res.t_logits  = nullptr;
        res.t_h_nextn = nullptr;
        res.t_embd   = out;
    }
    if (!range.is_head()) {
        const auto it = find(0);
        ggml_tensor * hidden = *it;
        if (hidden->view_src != nullptr || hidden->type != GGML_TYPE_F32 ||
                ggml_nelements(hidden) != (int64_t) hparams.n_embd_inp()*params.ubatch.n_tokens) {
            throw std::runtime_error(format("layer range not supported: '%s' is not a plain hidden state", hidden->name));
        }
        hidden->op = GGML_OP_NONE;
        std::fill(std::begin(hidden->src), std::end(hidden->src), nullptr);
        res.add_input(std::make_unique<llm_graph_input_layer_range>(hidden, hparams.n_embd_inp()));
        nodes.erase(nodes.begin(), it + 1);
    }

    ggml_graph_clear(gf);
    for (ggml_tensor * t : nodes) {
        ggml_build_forward_expand(gf, t);
    }
    for (const auto & [t, f] : flags) {
        t->flags = f;
    }
    ggml_context * ctx = res.get_ctx();
    const char * ctx_mem = (const char *) ggml_get_mem_buffer(ctx);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        for (const ggml_tensor * src : ggml_graph_node(gf, i)->src) {
            const bool in_graph = (const char *) src >= ctx_mem && (const char *) src < ctx_mem + ggml_get_mem_size(ctx);
            if (src && !in_graph && !src->buffer && !src->view_src) {
                throw std::runtime_error(format("layer range not supported: layers [%u, %u) need '%s' from outside the range",
                    range.start, range.end, src->name));
            }
        }
    }
    // the layer in front of the range runs on no device: do not let it switch off fused ops
    auto & fused = res.fused_nodes;
    fused.erase(std::remove_if(fused.begin(), fused.end(), [&](const llm_graph_fused_node & node) {
        const auto * begin = ggml_graph_nodes(gf);
        const auto * end   = begin + ggml_graph_n_nodes(gf);
        return std::find(begin, end, node.tensor) == end;
    }), fused.end());

    if (!range.is_head()) {
        ggml_set_input(outputs[0]);
    }

    // the inputs are filled whether or not the range uses them, so all of them need memory
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_build_forward_expand(gf, t);
        }
    }
}
