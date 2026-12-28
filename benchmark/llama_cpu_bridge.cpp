// Small benchmark-only C ABI for llama.cpp b13741. All token selection and
// cached decode stay in C++. Logit copies are used only outside timed requests.
#include "llama.h"
#include <algorithm>
#include <cstdint>
#include <memory>

#ifdef _WIN32
#define BRIDGE extern "C" __declspec(dllexport)
#else
#define BRIDGE extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct Stream {
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    int32_t pos = 0;

    ~Stream() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
    }
};

struct Runner {
    llama_model * model = nullptr;
    llama_context_params params{};
    int32_t vocab = 0;
    // A second context is only created for independent full-prefix checks.
    std::unique_ptr<Stream> streams[2];

    ~Runner() {
        for (auto & stream : streams) stream.reset();
        if (model) llama_model_free(model);
        llama_backend_free();
    }

    Stream * stream(int slot) {
        if (!streams[slot]) {
            auto s = std::make_unique<Stream>();
            s->ctx = llama_init_from_model(model, params);
            if (!s->ctx || !llama_get_memory(s->ctx) ||
                llama_n_threads(s->ctx) != params.n_threads ||
                llama_n_threads_batch(s->ctx) != params.n_threads_batch) return nullptr;
            s->batch = llama_batch_ext_init(s->ctx);
            if (!s->batch) return nullptr;
            streams[slot] = std::move(s);
        }
        return streams[slot].get();
    }
};
} // namespace

BRIDGE Runner * bench_open(const char * folder, const char * file, int32_t capacity,
                           int32_t threads, int32_t * info) noexcept {
    try {
        ggml_backend_load_all_from_path(folder);
        llama_backend_init();
        auto r = std::make_unique<Runner>();
        auto mp = llama_model_default_params();
        ggml_backend_dev_t no_offload[] = { nullptr };
        mp.devices = no_offload;
        mp.n_gpu_layers = 0;
        r->model = llama_model_load_from_file(file, mp);
        if (!r->model || capacity <= 0 || capacity > llama_model_n_ctx_train(r->model)) return nullptr;
        r->vocab = llama_vocab_n_tokens(llama_model_get_vocab(r->model));
        if (r->vocab <= 0 || threads < 1) return nullptr;
        auto & p = r->params;
        p = llama_context_default_params();
        p.n_ctx = p.n_batch = p.n_ubatch = capacity;
        p.n_threads = p.n_threads_batch = threads;
        p.type_k = p.type_v = GGML_TYPE_F32;
        p.offload_kqv = p.op_offload = false;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        Stream * s = r->stream(0);
        if (!s) return nullptr;
        info[0] = r->vocab;
        info[1] = llama_n_ctx(s->ctx);
        info[2] = llama_n_batch(s->ctx);
        info[3] = llama_n_ubatch(s->ctx);
        return r.release();
    } catch (...) {
        return nullptr;
    }
}

BRIDGE void bench_close(Runner * r) noexcept { delete r; }

BRIDGE int bench_run(Runner * r, int slot, int32_t past, const int32_t * ids,
                     int32_t length, int32_t count, int32_t * output, float * last) noexcept {
    try {
        if (!r || slot < 0 || slot > 1 || length <= 0 || count <= 0 || past < 0 ||
            int64_t(past) + length + count - 1 > r->params.n_ctx) return -1;
        Stream * s = r->stream(slot);
        if (!s) return -2;
        if (past == 0) {
            // Forget every position. No cross-request prefix reuse.
            llama_memory_clear(llama_get_memory(s->ctx), false);
            s->pos = 0;
        }
        if (past != s->pos) return -3;
        for (int32_t step = 0; step < count; ++step) {
            llama_batch_ext_clear(s->batch);
            for (int32_t j = 0; j < length; ++j) {
                if (ids[j] < 0 || ids[j] >= r->vocab) return -4;
                const int32_t i = llama_batch_ext_add_token(s->batch, 0, ids[j]);
                const llama_pos pos = s->pos + j;
                if (i < 0 || !llama_batch_ext_set_pos(s->batch, i, &pos)) return -5;
            }
            if (!llama_batch_ext_set_output_logits(s->batch, length - 1, true)) return -6;
            if (llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->batch) != 0) return -7;
            s->pos += length;
            const float * logits = llama_get_logits_ith(s->ctx, -1);
            if (!logits) return -8;
            if (last && step == count - 1) std::copy_n(logits, r->vocab, last);
            output[step] = int32_t(std::max_element(logits, logits + r->vocab) - logits);
            ids = &output[step];
            length = 1;
        }
        return 0;
    } catch (...) {
        return -9;
    }
}
