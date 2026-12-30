// A model loaded in parts gives the same logits as the whole model, holds only its own layers, and uses the same fused ops.
//
// usage: test-layer-range model.gguf          check one model
//        test-layer-range dir/ supported.txt  check dir/<name>.gguf for every name in the list. The other models in dir/ must
//                                             refuse the cuts that do not work. "none" is an empty list

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr double NMSE_MAX = 1e-6;
static constexpr int    N_PROMPT = 96; // more than the sliding window of the generated models
static constexpr int    N_DECODE = 16;

struct refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct capture {
    std::string        name; // of the tensor to keep
    std::vector<float> data;
    int                n_flash_attn = 0;
};

static bool capture_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = (capture *) user_data;
    const bool want = cap->name == t->name;
    if (ask) {
        cap->n_flash_attn += t->op == GGML_OP_FLASH_ATTN_EXT;
        return want;
    }
    if (want) {
        GGML_ASSERT(ggml_n_dims(t) <= 2 && "the output of a part is one row per token");
        const size_t n = cap->data.size();
        cap->data.resize(n + ggml_nelements(t));
        ggml_backend_tensor_get(t, cap->data.data() + n, 0, ggml_nbytes(t));
    }
    return true;
}

struct part {
    llama_model_ptr   model;
    llama_context_ptr ctx;
    capture           cap;

    // layers [start, end), or the whole model with 0, 0
    part(const std::string & path, int start, int end) {
        llama_model_kv_override overrides[3] = {};
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        mparams.kv_overrides = overrides;
        char layers[32] = "";
        if (start != 0 || end != 0) {
            snprintf(layers, sizeof(layers), "%d:%d", start, end);
        }
        // the generated large Gemma 4 has no such key, because the model saver leaves out a zero
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        snprintf(overrides[0].key, sizeof(overrides[0].key), "gemma4.embedding_length_per_layer_input");
        if (layers[0]) {
            overrides[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            snprintf(overrides[1].key,     sizeof(overrides[1].key),     "layer_range");
            snprintf(overrides[1].val_str, sizeof(overrides[1].val_str), "%s", layers);
        }
        model.reset(llama_model_load_from_file(path.c_str(), mparams));
        if (!model) {
            throw refused("cannot load");
        }
        char range[32] = "";
        llama_model_meta_val_str(model.get(), "layer_range", range, sizeof(range));
        if (strcmp(range, layers) != 0) {
            throw std::runtime_error("the model does not say which layers it holds");
        }
        cap.name = "l_out-" + std::to_string(llama_model_n_layer(model.get()) - 1);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx             = 256;
        cparams.n_ubatch          = 128;
        cparams.n_threads         = 1;
        cparams.n_threads_batch   = 1;
        cparams.cb_eval           = capture_cb;
        cparams.cb_eval_user_data = &cap;
        ctx.reset(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw refused("cannot create a context");
        }
    }

    part(const part &) = delete;

    // runs tokens, or the hidden states of the part before
    void decode(const std::vector<llama_token> & tokens, int pos0, const std::vector<float> * hidden) {
        const int n_tokens = tokens.size();
        const int n_embd   = llama_model_n_embd_inp(model.get());
        if (hidden && (int) hidden->size() != n_tokens*n_embd) {
            throw std::runtime_error("hidden states with a wrong size");
        }
        // hidden states of a model with multi-axis positions need 4 positions per token
        const auto rope   = llama_model_rope_type(model.get());
        const int  n_axes = hidden && (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE) ? 3 : 1;

        std::vector<llama_pos>      pos(4*n_tokens, 0);
        std::vector<int32_t>        n_seq_id(n_tokens, 1);
        llama_seq_id                seq_id = 0;
        std::vector<llama_seq_id *> seq_ids(n_tokens, &seq_id);
        std::vector<int8_t>         output(n_tokens, 1);
        for (int i = 0; i < n_axes*n_tokens; i++) {
            pos[i] = pos0 + i % n_tokens;
        }
        llama_batch batch = {
            n_tokens,
            hidden ? nullptr : const_cast<llama_token *>(tokens.data()),
            hidden ? const_cast<float *>(hidden->data()) : nullptr,
            pos.data(), n_seq_id.data(), seq_ids.data(), output.data(),
        };
        cap.data.clear();
        if (llama_decode(ctx.get(), batch) != 0) {
            throw std::runtime_error("decode failed");
        }
        if (!cap.data.empty() && (int) cap.data.size() != n_tokens*llama_model_n_embd_out(model.get())) {
            throw std::runtime_error("the model does not say how wide its hidden states are");
        }
    }

    std::vector<float> logits(int n_tokens) const {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        std::vector<float> res;
        for (int i = 0; i < n_tokens; i++) {
            const float * l = llama_get_logits_ith(ctx.get(), i);
            if (!l) {
                throw std::runtime_error("no logits");
            }
            res.insert(res.end(), l, l + n_vocab);
        }
        return res;
    }

    // bytes of weights and of KV cache
    std::pair<size_t, size_t> memory() const {
        std::pair<size_t, size_t> res;
        for (const auto & [buft, data] : llama_get_memory_breakdown(ctx.get())) {
            res.first  += data.model;
            res.second += data.context;
        }
        return res;
    }
};

struct step {
    std::vector<llama_token> tokens;
    std::vector<float>       logits;
};

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double err = 0.0;
    double ref = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        err += (a[i] - b[i])*(a[i] - b[i]);
        ref += a[i]*a[i];
    }
    return a.size() == b.size() && std::isfinite(err) && ref > 0.0 ? err/ref : INFINITY;
}

// the most that layers [start, end) can take: their tensors, those outside the layers, and padding.
// Only the first part has the tokens, so no other holds the table that is read with them
static size_t weights_max(const std::string & path, int start, int end) {
    gguf_context_ptr gguf(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }));
    size_t res = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); i++) {
        const char * name = gguf_get_tensor_name(gguf.get(), i);
        int il = -1;
        if (start > 0 && strcmp(name, "per_layer_token_embd.weight") == 0) {
            continue;
        }
        if (sscanf(name, "blk.%d.", &il) != 1 || (il >= start && il < end)) {
            res += gguf_get_tensor_size(gguf.get(), i) + 256;
        }
    }
    return res;
}

struct temp_file {
    std::string path;

    explicit temp_file(std::string path) : path(std::move(path)) {}
    temp_file(const temp_file &) = delete;
    ~temp_file() { std::remove(path.c_str()); }
};

// a file without the tensors of the layers outside [start, end)
static std::unique_ptr<temp_file> write_part(const std::string & path, int start, int end) {
    ggml_context * ctx = nullptr;
    gguf_context_ptr in(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx }));
    ggml_context_ptr ctx_ptr(ctx);
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), in.get());
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        int il = -1;
        if (gguf_find_tensor(in.get(), t->name) >= 0 && (sscanf(t->name, "blk.%d.", &il) != 1 || (il >= start && il < end))) {
            gguf_add_tensor(out.get(), t);
        }
    }
    auto res = std::make_unique<temp_file>(path + "." + std::to_string(start) + ".part");
    if (!gguf_write_to_file(out.get(), res->path.c_str(), false)) {
        throw std::runtime_error("cannot write " + res->path);
    }
    return res;
}

// a model with these tensors in every layer, in place of those with the same name: some archs read a size or a feature from
// the tensors in the file, and the generated models have one kind
static std::unique_ptr<temp_file> write_variant(const std::string & path, const std::vector<std::pair<std::string, std::array<int64_t, 2>>> & tensors) {
    ggml_context * ctx = nullptr;
    gguf_context_ptr in(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx }));
    ggml_context_ptr ctx_in(ctx);
    if (!in) {
        throw std::runtime_error("cannot read " + path);
    }
    ggml_context_ptr ctx_new(ggml_init({ 64u*1024*1024, nullptr, false }));
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), in.get());
    int n_layer = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const std::string name = t->name;
        int il = -1;
        if (sscanf(t->name, "blk.%d.", &il) == 1) {
            n_layer = std::max(n_layer, il + 1);
        }
        const bool replaced = std::any_of(tensors.begin(), tensors.end(), [&](const auto & v) {
            return name == "blk." + std::to_string(il) + "." + v.first;
        });
        if (!replaced && gguf_find_tensor(in.get(), t->name) >= 0) {
            gguf_add_tensor(out.get(), t);
        }
    }
    uint32_t seed = 1;
    for (int il = 0; il < n_layer; il++) {
        for (const auto & [suffix, ne] : tensors) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx_new.get(), GGML_TYPE_F32, ne[0], ne[1]);
            ggml_format_name(t, "blk.%d.%s", il, suffix.c_str());
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                seed = seed*1664525u + 1013904223u;
                ((float *) t->data)[i] = (seed >> 8)/float(1 << 24) - 0.5f;
            }
            gguf_add_tensor(out.get(), t);
        }
    }
    auto res = std::make_unique<temp_file>(path + ".variant");
    if (!gguf_write_to_file(out.get(), res->path.c_str(), false)) {
        throw std::runtime_error("cannot write " + res->path);
    }
    return res;
}

// throws at the first difference, returns the worst error
static double check_cuts(const std::string & path, const std::vector<int> & bounds, const part & whole, const std::vector<step> & steps) {
    const bool part_files = bounds.size() > 3; // two parts share the whole file, more have a file each
    std::vector<std::unique_ptr<temp_file>> files;
    std::vector<std::unique_ptr<part>> parts;
    size_t kv_size = 0;
    for (size_t i = 0; i + 1 < bounds.size(); i++) {
        if (part_files) {
            files.push_back(write_part(path, bounds[i], bounds[i + 1]));
        }
        parts.push_back(std::make_unique<part>(part_files ? files.back()->path : path, bounds[i], bounds[i + 1]));
        if (i + 2 == bounds.size()) {
            parts.back()->cap.name.clear(); // the last part hands nothing on
        }
        const auto [weights, kv] = parts.back()->memory();
        if (weights > weights_max(path, bounds[i], bounds[i + 1])) {
            throw std::runtime_error("a part holds weights of other layers");
        }
        kv_size += kv;
    }
    // the empty layer in front of a part has a cache of its own only when no layer of the part has the same kind of cache
    const size_t kv_max = whole.memory().second + (parts.size() - 1)*part(path, 0, 1).memory().second;
    if (kv_size > kv_max + 4096*parts.size()) {
        throw std::runtime_error("the parts have a KV cache of " + std::to_string(kv_size) + " bytes, more than " + std::to_string(kv_max));
    }

    double worst = 0.0;
    int    pos   = 0;
    for (const auto & s : steps) {
        const std::vector<float> * hidden = nullptr;
        for (auto & p : parts) {
            p->decode(s.tokens, pos, hidden);
            hidden = &p->cap.data;
        }
        worst = std::max(worst, nmse(s.logits, parts.back()->logits(s.tokens.size())));
        if (worst > NMSE_MAX) {
            throw std::runtime_error("wrong logits at position " + std::to_string(pos) + ", error " + std::to_string(worst));
        }
        pos += s.tokens.size();
    }

    int n_flash_attn = 0;
    for (const auto & p : parts) {
        n_flash_attn += p->cap.n_flash_attn;
    }
    if (n_flash_attn != whole.cap.n_flash_attn) {
        throw std::runtime_error("the parts do not use flash attention like the whole model");
    }
    return worst;
}

// the fewest layers the first part can have: all those that read the table of the tokens
static int first_part_min(const std::string & path) {
    gguf_context_ptr gguf(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }));
    const int64_t arch = gguf_find_key(gguf.get(), "general.architecture");
    const int64_t key  = gguf_find_key(gguf.get(), (std::string(gguf_get_val_str(gguf.get(), arch)) + ".ple.layers").c_str());
    int res = 1;
    if (key >= 0) {
        const auto * layers = (const uint32_t *) gguf_get_arr_data(gguf.get(), key);
        for (size_t i = 0; i < gguf_get_arr_n(gguf.get(), key); i++) {
            res = std::max(res, (int) layers[i] + 1);
        }
    }
    return res;
}

static bool check_model(const std::string & path, bool supported) {
    std::string where = "whole";
    try {
        part whole(path, 0, 0);
        whole.cap.name.clear();

        const int n_layer = llama_model_n_layer(whole.model.get());
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(whole.model.get()));

        const int n_first = supported ? first_part_min(path) : 1;

        // a prompt, then token by token
        std::vector<step> steps;
        std::vector<llama_token> tokens(N_PROMPT);
        for (int i = 0; i < N_PROMPT; i++) {
            tokens[i] = (i*37 + 11) % std::min(n_vocab, 128);
        }
        int pos = 0;
        for (int i = 0; i <= N_DECODE; i++) {
            whole.decode(tokens, pos, nullptr);
            steps.push_back({ tokens, whole.logits(tokens.size()) });
            pos += tokens.size();
            const auto last = steps.back().logits.end() - n_vocab;
            tokens = { (llama_token) (std::max_element(last, last + n_vocab) - last) };
        }

        std::vector<std::vector<int>> cuts;
        for (int k = 1; k < n_layer; k++) {
            cuts.push_back({ 0, k, n_layer });
        }
        if (n_layer > 2) {
            const int k = std::max(n_layer/3, n_first);
            cuts.push_back({ 0, k, std::max(k + 1, 2*n_layer/3), n_layer });
        }
        double worst     = 0.0;
        int    n_refused = 0;
        for (const auto & bounds : cuts) {
            where = "cut at";
            for (size_t i = 1; i + 1 < bounds.size(); i++) {
                where += " " + std::to_string(bounds[i]);
            }
            try {
                worst = std::max(worst, check_cuts(path, bounds, whole, steps));
            } catch (const refused &) {
                if (supported && bounds[1] >= n_first) {
                    throw;
                }
                n_refused++;
                continue;
            }
            if (bounds[1] < n_first) {
                throw std::runtime_error("this cut must be refused");
            }
        }
        printf("OK    %s: %zu cuts, %d refused, worst error %.1e\n", path.c_str(), cuts.size(), n_refused, worst);
        return !cuts.empty();
    } catch (const std::exception & err) {
        if (!supported && where == "whole") {
            printf("SKIP  %s: %s\n", path.c_str(), err.what()); // not a model that runs on its own
            return true;
        }
        printf("FAIL  %s: %s: %s\n", path.c_str(), where.c_str(), err.what());
        return false;
    }
}

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s model.gguf | dir/ supported.txt\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    if (argc == 2) {
        return check_model(argv[1], true) ? 0 : 1;
    }

    std::ifstream list(argv[2]);
    if (!list && strcmp(argv[2], "none") != 0) {
        fprintf(stderr, "cannot read %s\n", argv[2]);
        return 2;
    }
    std::set<std::string> supported;
    std::string name;
    int n_ok     = 0;
    int n_failed = 0;
    while (list >> name) {
        supported.insert(name);
        (check_model(std::string(argv[1]) + "/" + name + ".gguf", true) ? n_ok : n_failed)++;
    }
    for (const auto & file : std::filesystem::directory_iterator(argv[1])) {
        if (file.path().extension() == ".gguf" && supported.count(file.path().stem().string()) == 0) {
            (check_model(file.path().string(), false) ? n_ok : n_failed)++;
        }
    }
    if (!supported.empty()) {
        const std::string dir = std::string(argv[1]) + "/";
        const auto gate = write_variant(dir + "laguna-moe.gguf",      { { "attn_gate.weight", { 160, 160 } } });
        const auto ada  = write_variant(dir + "mistral3-dense.gguf",  { { "ffn_norm_ada_down.weight", { 256, 8 } }, { "ffn_norm_ada_up.weight", { 8, 256 } } });
        for (const auto & variant : { gate->path, ada->path }) {
            (check_model(variant, true) ? n_ok : n_failed)++;
        }
    }
    printf("%d OK, %d failed\n", n_ok, n_failed);
    return n_ok > 0 && n_failed == 0 ? 0 : 1;
}
