#pragma once

#include <torch/extension.h>
#include <pybind11/pybind11.h>

#include "_sequence_transport.hpp"

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace deepinfer::flops_estimator_dao {

using Values = std::vector<int64_t>;
using deepinfer::sequence_dao::detail::Session;

inline int timeout_ms() {
    const char *setting = std::getenv("DEEPINFER_DAO_FLOPS_ESTIMATOR_TIMEOUT_MS");
    if (!setting || !*setting) return 120000;
    const std::string_view text(setting);
    int value;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < 1)
        throw std::invalid_argument("FlopsEstimator Dao: expected a positive timeout in milliseconds");
    return value;
}

template <class Range>
inline std::string integers(const Range &values) {
    std::string out = "[";
    for (const auto value : values) {
        if (out.size() > 1) out += ',';
        out += std::to_string(static_cast<int64_t>(value));
    }
    out += ']';
    return out;
}

// Only decimal integers, nested arrays, and literal operation names enter the wire.
inline std::string array(std::initializer_list<std::string> fields) {
    std::string out = "[";
    for (const auto &field : fields) {
        if (out.size() > 1) out += ',';
        out += field;
    }
    out += ']';
    return out;
}

inline Values exchange(std::initializer_list<std::string> fields) {
    thread_local Session session("DEEPINFER_DAO_FLOPS_ESTIMATOR_DRIVER", "_flops_estimator_driver.dao", timeout_ms());
    const auto frame = array(fields) + '\n';
    auto reply = session.exchange(frame);
    if (reply.empty()) throw std::runtime_error("FlopsEstimator Dao: empty response");
    if (reply.front() != 0) {
        if (reply.size() == 1) {
            switch (reply.front()) {
            case 1: TORCH_CHECK(false, "FLOPs estimator requires KProject for index attention");
            case 2: TORCH_CHECK(false, "invalid sequence lengths");
            case 3: TORCH_CHECK(false, "full_len must cover the prefill chunk");
            case 4: TORCH_CHECK(false, "invalid SWA valid start");
            }
        }
        throw std::runtime_error("FlopsEstimator Dao: invalid error response");
    }
    reply.erase(reply.begin());
    return reply;
}

inline int integer(const py::object &metadata, const char *field) {
    return metadata.attr(field).cast<int>();
}

template <class T>
inline std::string column(const py::object &metadata, const char *field) {
    return integers(metadata.attr(field).cast<std::vector<T>>());
}

inline std::string init_attention(const py::object &metadata, const std::string &mode, int keep_tokens) {
    // Braced initializers read left to right. Finish the attention phase before
    // touching non-attention properties: pybind getters and conversions can raise.
    const Values dimensions = {
        integer(metadata, "n_layer"), integer(metadata, "n_prefill_layer"), integer(metadata, "n_embed"),
        integer(metadata, "n_head"), integer(metadata, "q_lora_rank"), integer(metadata, "q_head_dim"),
        integer(metadata, "o_head_dim"), integer(metadata, "n_wv_group"), integer(metadata, "window_size"),
    };
    const py::object shared = metadata.attr("shared_layer_metadata");
    const auto columns = array({
        column<int>(metadata, "kv_compress_ratio_list"), column<int>(metadata, "topk_tokens"),
        column<int>(metadata, "index_attn_num_heads"), column<int>(metadata, "index_attn_head_dim"),
        column<int>(shared, "index_candidate_blocks"), column<int>(shared, "index_candidate_block_size"),
        column<bool>(metadata, "has_packed_kv_list"), column<bool>(metadata, "use_swa_list"),
        column<bool>(metadata, "indexer_use_kproj_list"), column<bool>(shared, "is_kv_source_list"),
        column<bool>(shared, "is_index_source_list"), column<bool>(shared, "is_index_k_source_list"),
    });
    const std::vector<unsigned char> bytes(mode.begin(), mode.end());
    return integers(exchange({"\"attention\"", integers(bytes), std::to_string(keep_tokens), integers(dimensions), columns}));
}

inline std::string hc_inputs(const py::object &metadata) {
    if (!metadata.attr("hc_enabled").cast<bool>()) return "[]";
    return integers(Values{integer(metadata, "n_embed"), integer(metadata, "hc_mult"), metadata.attr("hc_shifted").cast<bool>()});
}

inline std::string engram_inputs(const py::object &metadata) {
    const auto config = metadata.attr("engram_cfg").cast<py::dict>();
    if (config.empty()) return "[]";
    return array({
        std::to_string(integer(metadata, "n_embed")), std::to_string(integer(metadata, "hc_mult")),
        integers(config["n_embed_per_ngram"].cast<std::vector<int>>()), integers(config["engram_layer_ids"].cast<std::vector<int>>()),
    });
}

inline std::string init_remaining(const py::object &metadata, const std::string &attention) {
    const Values projections = {
        integer(metadata, "n_layer"), integer(metadata, "n_prefill_layer"), integer(metadata, "n_embed"),
        integer(metadata, "moe_intermediate_size"), integer(metadata, "moe_top_k"), integer(metadata, "n_shared_experts"),
        integer(metadata, "n_embed"), integer(metadata, "n_routed_experts"),
    };
    return integers(exchange({
        "\"finish\"", attention, integers(projections), hc_inputs(metadata), engram_inputs(metadata),
        integers(Values{integer(metadata, "n_embed"), integer(metadata, "vocab_size")}),
    }));
}

} // namespace deepinfer::flops_estimator_dao

// Count target-model contractions with two operations per multiply-add. Inputs
// come from the original pybind interface; Dao constructs the coefficients and
// computes both estimates, including compact queries and corrected SWA windows.
class FlopsEstimator {
public:
    FlopsEstimator(const py::object &metadata, const std::string &yoco_mode = "off", int keep_tokens = 0)
        : state_(deepinfer::flops_estimator_dao::init_remaining(
              metadata, deepinfer::flops_estimator_dao::init_attention(metadata, yoco_mode, keep_tokens))) {}

    std::pair<int64_t, int64_t> calc_flops(int q, int k, bool is_prompt, int full_len, int swa_valid_start = 0) const {
        using namespace deepinfer::flops_estimator_dao;
        const auto reply = exchange({"\"calc\"", state_, std::to_string(q), std::to_string(k), std::to_string(is_prompt),
                                     std::to_string(full_len), std::to_string(swa_valid_start)});
        if (reply.size() != 2) throw std::runtime_error("FlopsEstimator Dao: expected attention and total FLOPs");
        return {reply[0], reply[1]};
    }

private:
    // Immutable integer snapshot. Each calculation is independent of furnace
    // process state and can use the current thread's session after a fork.
    std::string state_;
};
