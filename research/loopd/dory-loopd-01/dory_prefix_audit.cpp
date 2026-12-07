// DORY-LOOPD-02: forced-prefix numerical localization, research only.
// Same llama C ABI as dory_lookup.cpp. No sampling, adapter or deployment changes.
#include "llama.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using Tokens = std::vector<llama_token>;
using Logits = std::vector<float>;
using Rows = std::vector<Logits>;

static void decode_auto(llama_context *ctx, Tokens ids) {
    if (ids.empty() || llama_decode(ctx, llama_batch_get_one(ids.data(), ids.size())))
        throw std::runtime_error("automatic decode failed");
}

static Rows decode_explicit(llama_context *ctx, const Tokens &ids, int pos,
                            int nv, bool collect = false) {
    auto b = llama_batch_init(ids.size(), 0, 1);
    b.n_tokens = ids.size();
    for (int i = 0; i < b.n_tokens; ++i) {
        b.token[i] = ids[i];
        b.pos[i] = pos + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = collect ? 1 : (i == b.n_tokens - 1);
    }
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc) throw std::runtime_error("explicit decode failed");
    Rows rows;
    if (collect) {
        for (int i = 0; i < (int)ids.size(); ++i) {
            const float *p = llama_get_logits_ith(ctx, i);
            if (!p) throw std::runtime_error("missing row logits");
            rows.emplace_back(p, p + nv); // copy before next decode
        }
    }
    return rows;
}

static Tokens slice(const Tokens &v, int begin, int end) {
    if (begin < 0 || end < begin || end > (int)v.size())
        throw std::runtime_error("invalid token slice");
    return Tokens(v.begin() + begin, v.begin() + end);
}

static void rollback(llama_context *ctx, int pos) {
    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1))
        throw std::runtime_error("rollback failed");
}

static void serial_prefix(llama_context *ctx, const Tokens &gold, int begin, int end) {
    for (int i = begin; i < end; ++i) decode_auto(ctx, {gold[i]});
}

struct Arm {
    const char *name;
    const char *prefix;
    int tail_width;
    bool auto_tail;
    bool future_poison;
};

static Rows run_arm(llama_model *model, const llama_context_params &cp,
                    const Tokens &prompt, const Tokens &gold, int nv, const Arm &a) {
    // Independent fresh context; model weights are shared. No state is imported.
    std::unique_ptr<llama_context, decltype(&llama_free)> owner(
        llama_init_from_model(model, cp), llama_free);
    auto *ctx = owner.get();
    if (!ctx) throw std::runtime_error("fresh context allocation failed");
    const int n = prompt.size();
    const std::string prefix = a.prefix;
    if (prefix == "cold") {
        Tokens full = prompt;
        full.insert(full.end(), gold.begin(), gold.begin() + 12);
        decode_auto(ctx, full);
    } else {
        decode_auto(ctx, prompt);
        if (prefix == "serial") {
            serial_prefix(ctx, gold, 0, 12);
        } else if (prefix == "chunk" || prefix == "noop_rm") {
            for (int j = 0; j < 12; j += 4) {
                // All logits requested, matching original speculative path.
                decode_explicit(ctx, slice(gold, j, j+4), n+j, nv, true);
                if (prefix == "noop_rm") rollback(ctx, n+j+4);
            }
        } else if (prefix == "real_rm") {
            serial_prefix(ctx, gold, 0, 8);
            Tokens wrong = slice(gold, 8, 12);
            wrong[2] = (wrong[2] + 1) % nv;
            wrong[3] = (wrong[3] + 1) % nv;
            decode_explicit(ctx, wrong, n+8, nv, true);
            rollback(ctx, n+10);
            serial_prefix(ctx, gold, 10, 12);
        } else {
            throw std::runtime_error("unknown prefix construction");
        }
    }
    Tokens tail = slice(gold, 12, 16);
    if (a.future_poison) {
        // Rows 0 and 1 must be unaffected by changes at strictly future positions.
        tail[2] = (tail[2] + 1) % nv;
        tail[3] = (tail[3] + 1) % nv;
    }
    Rows result;
    for (int j = 0; j < (int)tail.size(); j += a.tail_width) {
        const Tokens block = slice(tail, j, std::min<int>(j+a.tail_width, tail.size()));
        if (a.auto_tail) {
            decode_auto(ctx, block);
            const float *p = llama_get_logits_ith(ctx, -1);
            if (!p) throw std::runtime_error("missing auto logits");
            result.emplace_back(p, p+nv);
        } else {
            auto rows = decode_explicit(ctx, block, n+12+j, nv, true);
            result.insert(result.end(), rows.begin(), rows.end());
        }
    }
    if (result.size() != 4) throw std::runtime_error("unexpected result shape");
    return result;
}

static json compare(const Logits &row, const Logits &ref, int expected) {
    if (row.size() != ref.size() || row.size() < 2)
        throw std::runtime_error("logit size mismatch");
    int best = std::max_element(row.begin(), row.end()) - row.begin();
    int ref_best = std::max_element(ref.begin(), ref.end()) - ref.begin();
    int second = best == 0 ? 1 : 0;
    bool finite = true;
    double max_abs = 0.0, sum_sq = 0.0;
    for (int i=0; i<(int)row.size(); ++i) {
        finite = finite && std::isfinite(row[i]) && std::isfinite(ref[i]);
        if (i != best && row[i] > row[second]) second = i;
        double d = (double)row[i] - ref[i];
        max_abs = std::max(max_abs, std::abs(d));
        sum_sq += d*d;
    }
    return {
        {"best", best}, {"runner_up", second}, {"ref_best", ref_best},
        {"best_logit", row[best]}, {"runner_up_logit", row[second]},
        {"margin", (double)row[best]-row[second]}, {"historical_expected", expected},
        {"historical_expected_logit", row.at(expected)},
        {"token_26223_logit", row.at(26223)}, {"token_44433_logit", row.at(44433)},
        {"finite", finite}, {"argmax_match", finite && best == ref_best},
        {"max_abs", finite ? json(max_abs) : json(nullptr)},
        {"rms", finite ? json(std::sqrt(sum_sq / row.size())) : json(nullptr)}
    };
}

int main(int argc, char **argv) try {
    if (argc != 4) throw std::runtime_error("MODEL LOOPS GPU_LAYERS");
    ggml_backend_load_all();
    llama_backend_init();
    llama_model_kv_override ov[2]{};
    std::strcpy(ov[0].key, "dory.num_loops");
    ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    ov[0].val_i64 = std::stoi(argv[2]);
    auto mp = llama_model_default_params();
    mp.kv_overrides = ov;
    mp.n_gpu_layers = std::stoi(argv[3]);
    auto *m = llama_model_load_from_file(argv[1], mp);
    if (!m) throw std::runtime_error("model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *v = llama_model_get_vocab(m);
    int nv = llama_vocab_n_tokens(v);
    std::string line;
    if (!std::getline(std::cin, line)) throw std::runtime_error("missing input");
    const auto input = json::parse(line);
    const auto prompt_text = input.at("prompt").get<std::string>();
    const auto gold = input.at("oracle").get<Tokens>();
    if (gold.size() != 16 || nv <= 44433 ||
        std::any_of(gold.begin(), gold.end(), [&](int t) { return t<0 || t>=nv; }))
        throw std::runtime_error("wrong frozen diagnostic continuation");
    if (gold[14] != 26223 || gold[15] != 44433)
        throw std::runtime_error("historical divergent pair mismatch");
    Tokens prompt(512);
    const int n = llama_tokenize(v, prompt_text.data(), prompt_text.size(),
        prompt.data(), prompt.size(), false, true);
    if (n != 31) throw std::runtime_error("historical prompt token count mismatch");
    prompt.resize(n);

    const std::vector<Arm> arms{
        {"serial_auto",       "serial", 1, true,  false},
        {"serial_explicit",   "serial", 1, false, false},
        {"serial_then_w2",    "serial", 2, false, false},
        {"serial_then_w4",    "serial", 4, false, false},
        {"serial_w4_poison",  "serial", 4, false, true},
        {"chunk_then_serial", "chunk",  1, false, false},
        {"chunk_then_w4",     "chunk",  4, false, false},
        {"chunk_noop_w4",     "noop_rm",4, false, false},
        {"rollback_serial",   "real_rm",1, false, false},
        {"rollback_w4",       "real_rm",4, false, false},
        {"cold_then_serial",  "cold",   1, false, false},
        {"cold_then_w4",      "cold",   4, false, false}
    };
    Rows reference, unpoisoned;
    for (const auto &a: arms) {
        auto rows = run_arm(m, cp, prompt, gold, nv, a);
        if (reference.empty()) reference = rows;
        if (std::string(a.name) == "serial_then_w4") unpoisoned = rows;
        // Only rows 0 and 1 have identical causal input prefixes in every arm.
        // Row 1 after consuming generated token 13 predicts generated token 14.
        json out = {
            {"arm",a.name},{"prefix",a.prefix},{"width",a.tail_width},
            {"prompt_tokens",n},{"loops",ov[0].val_i64},{"gpu_layers",mp.n_gpu_layers},
            {"pos13",compare(rows[0],reference[0],gold[13])},
            {"pos14",compare(rows[1],reference[1],gold[14])}
        };
        if (a.future_poison) {
            if (unpoisoned.empty()) throw std::runtime_error("missing poison control");
            out["poison_vs_clean_pos13"] = compare(rows[0],unpoisoned[0],gold[13]);
            out["poison_vs_clean_pos14"] = compare(rows[1],unpoisoned[1],gold[14]);
        }
        std::cout << out.dump() << std::endl;
    }
    llama_model_free(m);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
