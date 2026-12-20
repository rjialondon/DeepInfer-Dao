#pragma once

#include <optional>
#include <vector>

#include "_sequence_transport.hpp"
#include "sequence.hpp"

// Dao issues row operations in source order. Keep the borrowed optional and
// double vectors here so aliases, signed zero and NaN payloads survive intact.
inline std::vector<std::vector<double>> update_prompt_logprobs(
    const std::vector<SequenceMetadata *> &seq_metadata_list, const std::vector<std::optional<std::vector<double>>> &prompt_logprobs) {
    namespace wire = deepinfer::sequence_dao::detail;
    thread_local wire::Session session("DEEPINFER_DAO_PROCESS_OUTPUT_DRIVER", "process_output.dao",
                                       wire::frame_timeout_ms("DEEPINFER_DAO_PROCESS_OUTPUT_TIMEOUT_MS"));
    std::vector<int64_t> args{static_cast<int64_t>(seq_metadata_list.size()), static_cast<int64_t>(prompt_logprobs.size())};
    for (const auto &row : prompt_logprobs) args.push_back(row.has_value());
    std::vector<std::vector<double>> ret(seq_metadata_list.size());
    auto message = wire::request("update_prompt_logprobs", args);
    try {
        for (;;) {
            const auto event = session.exchange(message);
            if (event.size() == 1 && event[0] == 0) return ret;
            if (event.size() == 1 && event[0] == -1) {
                TORCH_CHECK(seq_metadata_list.size() == prompt_logprobs.size());
                throw std::runtime_error("process_output Dao: spurious size error");
            }
            if (event.size() != 2 || event[1] < 0 || static_cast<size_t>(event[1]) >= seq_metadata_list.size())
                throw std::runtime_error("process_output Dao: invalid row");
            const auto i = static_cast<size_t>(event[1]);
            auto *seq_metadata = seq_metadata_list[i];
            if (!seq_metadata || !prompt_logprobs.at(i))
                throw std::runtime_error("process_output Dao: unavailable row");
            auto &history = seq_metadata->prompt_logprobs;
            const auto &chunk = *prompt_logprobs[i];
            bool answer = true;
            switch (event[0]) {
            case 1: answer = history.has_value(); break;
            case 2:
                history = chunk;
                answer = seq_metadata->prompt_tokens != nullptr;
                break;
            case 3:
                history.value().insert(history.value().end(), chunk.begin(), chunk.end());
                answer = seq_metadata->prompt_tokens != nullptr;
                break;
            case 4: answer = seq_metadata->is_last_prompt_chunk(); break;
            case 5: ret[i] = history.value(); break;
            case -2:
                TORCH_CHECK(seq_metadata->prompt_tokens != nullptr);
                throw std::runtime_error("process_output Dao: spurious prompt error");
            default: throw std::runtime_error("process_output Dao: invalid operation");
            }
            message = answer ? "[1]\n" : "[0]\n";
        }
    } catch (...) {
        // A failed host callback can leave the driver waiting for its answer.
        session.close();
        throw;
    }
}
