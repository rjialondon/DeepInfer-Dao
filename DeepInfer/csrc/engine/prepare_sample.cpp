#include "prepare_sample.hpp"
#include "../copy_streams.hpp"
#include "_sequence_transport.hpp"
#include "scheduler.hpp"
#include "input_metadata/prepare_tensor_input.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

using Values = std::vector<int64_t>;

int sample_timeout_ms() {
    const char *setting = std::getenv("DEEPINFER_DAO_PREPARE_SAMPLE_TIMEOUT_MS");
    if (!setting || !*setting) return 120000;
    const std::string_view text(setting);
    int ms;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), ms);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || ms < 1)
        throw std::invalid_argument("prepare_sample Dao: expected a positive timeout in milliseconds");
    return ms;
}

[[noreturn]] void bad_plan() {
    throw std::runtime_error("prepare_sample Dao: invalid response");
}

Values sample_exchange(const std::string &frame) {
    using namespace deepinfer::sequence_dao::detail;
    thread_local Session session("DEEPINFER_DAO_PREPARE_SAMPLE_DRIVER", "_prepare_sample_driver.dao", sample_timeout_ms());
    auto reply = session.exchange(frame);
    if (reply.empty()) bad_plan();
    return reply;
}

Values sample_call(std::string_view op, const Values &args) {
    return sample_exchange(deepinfer::sequence_dao::detail::request(op, args));
}

Values array_call(std::string_view op, const Values &args) {
    std::string frame = "[\"" + std::string(op) + "\",[";
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) frame += ',';
        frame += std::to_string(args[i]);
    }
    frame += "]]\n";
    return sample_exchange(frame);
}

void expect(const Values &reply, size_t size) {
    if (reply.size() != size || reply[0] != 0) bad_plan();
}

[[noreturn]] void token_error(int64_t token_id) {
    TORCH_CHECK_GE(token_id, std::numeric_limits<int32_t>::min()) << "Token ID " << token_id << " cannot be represented as int32.";
    TORCH_CHECK_LE(token_id, std::numeric_limits<int32_t>::max()) << "Token ID " << token_id << " cannot be represented as int32.";
    bad_plan();
}

int init(const std::vector<SequenceMetadata *> &seq_metadata_list, int max_mtp_tokens, bool is_prompt,
         bool yoco_compaction, int yoco_prefill_keep_tokens) {
    const auto reply = sample_call("init", {static_cast<int64_t>(seq_metadata_list.size()), max_mtp_tokens,
        !seq_metadata_list.empty() && seq_metadata_list.front() != nullptr, is_prompt, yoco_compaction, yoco_prefill_keep_tokens});
    switch (reply[0]) {
    case 0: expect(reply, 2); return static_cast<int>(reply[1]);
    case 1: TORCH_CHECK(!seq_metadata_list.empty(), "Sampling requires at least one sequence."); break;
    case 2: TORCH_CHECK_GE(max_mtp_tokens, 0); break;
    case 3: TORCH_CHECK(seq_metadata_list.front() != nullptr); break;
    case 4: TORCH_CHECK_GT(yoco_prefill_keep_tokens, 0); break;
    }
    bad_plan();
}

void validate_header(const SequenceMetadata *seq_metadata, bool is_prompt) {
    const auto reply = sample_call("header", {seq_metadata != nullptr, seq_metadata && seq_metadata->is_prompt, is_prompt,
        seq_metadata ? seq_metadata->seqlen_q : 0, seq_metadata ? seq_metadata->seqlen_k : 0});
    switch (reply[0]) {
    case 0: expect(reply, 1); return;
    case 5: TORCH_CHECK(seq_metadata != nullptr); break;
    case 6: TORCH_CHECK_EQ(seq_metadata->is_prompt, is_prompt) << "Mixed prefill and decode batches are unsupported."; break;
    case 7: TORCH_CHECK_GT(seq_metadata->seqlen_q, 0)
        << "Invalid sequence lengths: seqlen_q=" << seq_metadata->seqlen_q << ", seqlen_k=" << seq_metadata->seqlen_k << "."; break;
    case 8: TORCH_CHECK_GE(seq_metadata->seqlen_k, seq_metadata->seqlen_q)
        << "Invalid sequence lengths: seqlen_q=" << seq_metadata->seqlen_q << ", seqlen_k=" << seq_metadata->seqlen_k << "."; break;
    }
    bad_plan();
}

// SequenceMetadata borrows the live Sequence. Resolve the original getters again on
// the fill pass. Decode has no prompt storage and never needs either getter.
struct PromptState {
    bool last = false;
    int output_len = -1;
    PromptState() = default;
    explicit PromptState(const SequenceMetadata &s, bool read_output = true) {
        if (s.is_prompt && s.seq_data && (s.sampling.need_prompt_logprobs || s.sampling.first_n_token_no_eos == 1)) {
            last = s.is_last_prompt_chunk();
            if (last && read_output && s.sampling.first_n_token_no_eos == 1) output_len = s.seq_data->get_output_len();
        }
    }
};

struct Sizes {
    int64_t samples = 0;
    int64_t prompts = 0;
    int64_t suppressions = 0;
};

void count(const SequenceMetadata *seq_metadata, Sizes &sizes) {
    const bool needs_tokens = seq_metadata->is_prompt && seq_metadata->sampling.need_prompt_logprobs;
    const int64_t prompt_size = needs_tokens && seq_metadata->prompt_tokens
        ? static_cast<int64_t>(seq_metadata->prompt_tokens->size()) : -1;
    // A missing or short borrowed token span fails before any Sequence getter.
    // Supply placeholders for that failed read. Dao selects the upstream error.
    const auto prompt = !needs_tokens || seq_metadata->seqlen_k <= prompt_size
        ? PromptState(*seq_metadata) : PromptState{};
    const auto reply = sample_call("count", {seq_metadata->is_prompt, seq_metadata->seqlen_q, seq_metadata->seqlen_k,
        seq_metadata->sampling.need_prompt_logprobs, prompt_size, prompt.last,
        seq_metadata->sampling.first_n_token_no_eos, prompt.output_len});
    switch (reply[0]) {
    case 0:
        expect(reply, 4);
        sizes.samples += reply[1];
        sizes.prompts += reply[2];
        sizes.suppressions += reply[3];
        return;
    case 9: TORCH_CHECK(seq_metadata->prompt_tokens != nullptr); break;
    case 10: TORCH_CHECK_LE(static_cast<size_t>(seq_metadata->seqlen_k), seq_metadata->prompt_tokens->size()); break;
    }
    bad_plan();
}

SamplerInputs allocate_inputs(int64_t num_seqs, const Sizes &sizes, bool is_prompt, int nextn_token_cnt) {
    SamplerInputs prepared;
    auto &driver = prepared.driver.emplace();
    auto empty = [](int64_t n, torch::ScalarType dtype) { return torch::empty({n}, pinned(dtype)); };
    prepared.selected_token_indices = empty(sizes.samples, torch::kInt32);
    driver.kernel.logits.temperatures = empty(num_seqs, torch::kFloat32);
    driver.kernel.logits.top_ps = empty(num_seqs, torch::kFloat32);
    driver.kernel.logits.top_ks = empty(num_seqs, torch::kInt32);
    driver.kernel.seq_seeds = empty(num_seqs, torch::kUInt64);
    driver.kernel.sample_positions = empty(num_seqs, torch::kInt32);
    if (is_prompt) {
        auto &prefill = driver.prefill.emplace();
        auto &log = prefill.prompt_logprobs;
        if (sizes.prompts) prepared.selected_prompt_indices = empty(sizes.prompts, torch::kInt32);
        log.prompt_tokens = empty(sizes.prompts, torch::kInt32);
        log.logits.temperatures = empty(sizes.prompts, torch::kFloat32);
        log.logits.top_ps = empty(sizes.prompts, torch::kFloat32);
        log.logits.top_ks = empty(sizes.prompts, torch::kInt32);
        log.prompt_logprobs_lens.reserve(num_seqs);
        log.enabled.reserve(num_seqs);
        prefill.eos_suppression_rows.reserve(sizes.suppressions);
        prefill.eos_token_ids.reserve(sizes.suppressions);
    } else {
        auto &decode = prepared.decode.emplace();
        decode.mtp_first_token_positions = empty(num_seqs, torch::kInt32);
        decode.mtp_seqlens_q = empty(num_seqs, torch::kInt32);
        if (nextn_token_cnt > 0) {
            auto &spec = driver.speculative.emplace();
            spec.nextn_tokens = nextn_token_cnt;
            spec.mtp_info_read_rows = empty(sizes.samples, torch::kInt32);
            spec.mtp_info_write_slots = empty(num_seqs, torch::kInt32);
            spec.stop_token_ids = torch::empty({num_seqs, 2}, pinned(torch::kInt32));
        }
    }
    return prepared;
}

struct Offsets {
    int64_t sample = 0, prompt = 0, query = 0, model = 0;
};

struct Layout {
    int64_t selected_start, selected_count, position;
    int64_t log_count, log_row, log_token;
    int64_t suppress_eos, stop_id, read_start, read_count, write_slot;
    int64_t golden_count;
    Offsets next;
    bool has_golden;
    int64_t read_padding, stop_padding;
};

Layout layout(const SequenceMetadata *seq_metadata, const Offsets &offset, int nextn_token_cnt, bool compact, int keep) {
    const auto &s = *seq_metadata;
    const int seqlen_q = s.seqlen_q;
    const PromptState prompt(s, !(compact && s.sampling.need_prompt_logprobs));
    const auto reply = sample_call("layout", {s.is_prompt, nextn_token_cnt, compact, keep, seqlen_q, s.seqlen_k,
        s.sampling.need_prompt_logprobs, prompt.last, s.sampling.first_n_token_no_eos, prompt.output_len,
        s.is_prompt && compact && s.seq_data ? s.seq_data->get_len() : 0, s.sampling.eos_id, s.sampling.ignore_eos,
        s.is_prompt ? 0 : static_cast<int64_t>(s.mtp.draft_tokens.size()), s.mtp_info_read_slot, s.mtp_info_write_slot,
        offset.sample, offset.prompt, offset.query, offset.model,
        s.golden_token ? static_cast<int64_t>(s.golden_token->size()) : -1});
    switch (reply[0]) {
    case 0:
        expect(reply, 20);
        return {reply[1], reply[2], reply[3], reply[4], reply[5], reply[6], reply[7], reply[8], reply[9], reply[10],
                reply[11], reply[12], {reply[13], reply[14], reply[15], reply[16]}, reply[17] != 0, reply[18], reply[19]};
    case 11: TORCH_CHECK(!seq_metadata->sampling.need_prompt_logprobs,
        "prompt_logprobs is incompatible with yoco consumer compaction (should have been forced off at add_request)"); break;
    case 12: TORCH_CHECK(false, "sampling positions must reside in the yoco consumer keep range"); break;
    case 13: {
        const bool use_speculative_sampling = nextn_token_cnt > 0;
        TORCH_CHECK(use_speculative_sampling || seq_metadata->mtp.draft_tokens.empty());
        break;
    }
    case 14: TORCH_CHECK_EQ(seq_metadata->mtp.draft_tokens.size(), static_cast<size_t>(nextn_token_cnt))
        << "last_next_n_token must use the fixed per-request width nextn_token_cnt=" << nextn_token_cnt << "."; break;
    case 15: TORCH_CHECK_LE(seqlen_q, nextn_token_cnt + 1); break;
    case 16: TORCH_CHECK_GE(seq_metadata->mtp_info_read_slot, 0); break;
    case 17: TORCH_CHECK_GE(seq_metadata->mtp_info_write_slot, 0); break;
    case 18: case 19: token_error(s.sampling.eos_id);
    }
    bad_plan();
}

// Dao supplies the row spans. Check them against real tensor storage before
// taking a pointer, including spans crossing the native-engine boundary.
template <typename T>
T *destination(torch::Tensor &tensor, int64_t start, int64_t count) {
    if (start < 0 || count < 1 || start > tensor.numel() || count > tensor.numel() - start) bad_plan();
    return tensor.mutable_data_ptr<T>() + start;
}

void write_row(SamplerInputs &prepared, const SequenceMetadata &s, int64_t i, const Offsets &at, const Layout &plan) {
    auto &driver = *prepared.driver;
    auto &kernel = driver.kernel;
    kernel.logits.temperatures.mutable_data_ptr<float>()[i] = static_cast<float>(s.sampling.temperature);
    kernel.logits.top_ps.mutable_data_ptr<float>()[i] = static_cast<float>(s.sampling.top_p);
    kernel.logits.top_ks.mutable_data_ptr<int32_t>()[i] = s.sampling.top_k;
    kernel.seq_seeds.mutable_data_ptr<uint64_t>()[i] = s.sampling.seq_seed;
    kernel.sample_positions.mutable_data_ptr<int32_t>()[i] = static_cast<int32_t>(plan.position);
    auto *selected = destination<int32_t>(prepared.selected_token_indices, at.sample, plan.selected_count);
    std::iota(selected, selected + plan.selected_count, plan.selected_start);
    if (driver.prefill) {
        auto &prefill = *driver.prefill;
        auto &log = prefill.prompt_logprobs;
        log.enabled.push_back(s.sampling.need_prompt_logprobs);
        log.prompt_logprobs_lens.push_back(static_cast<int>(plan.log_count));
        if (plan.log_count) {
            if (!prepared.selected_prompt_indices || !s.prompt_tokens || plan.log_token < 0 ||
                plan.log_token > static_cast<int64_t>(s.prompt_tokens->size()) ||
                plan.log_count > static_cast<int64_t>(s.prompt_tokens->size()) - plan.log_token) bad_plan();
            auto *rows = destination<int32_t>(*prepared.selected_prompt_indices, at.prompt, plan.log_count);
            std::iota(rows, rows + plan.log_count, plan.log_row);
            std::copy_n(s.prompt_tokens->data() + plan.log_token, plan.log_count,
                        destination<int32_t>(log.prompt_tokens, at.prompt, plan.log_count));
            std::fill_n(destination<float>(log.logits.temperatures, at.prompt, plan.log_count), plan.log_count,
                        static_cast<float>(s.sampling.temperature));
            std::fill_n(destination<float>(log.logits.top_ps, at.prompt, plan.log_count), plan.log_count,
                        static_cast<float>(s.sampling.top_p));
            std::fill_n(destination<int32_t>(log.logits.top_ks, at.prompt, plan.log_count), plan.log_count, s.sampling.top_k);
        }
        if (plan.suppress_eos) {
            prefill.eos_suppression_rows.push_back(static_cast<int>(i));
            prefill.eos_token_ids.push_back(static_cast<int>(plan.stop_id));
        }
    } else {
        auto &decode = *prepared.decode;
        decode.mtp_first_token_positions.mutable_data_ptr<int32_t>()[i] = static_cast<int32_t>(at.query);
        decode.mtp_seqlens_q.mutable_data_ptr<int32_t>()[i] = s.seqlen_q;
        if (driver.speculative) {
            auto &spec = *driver.speculative;
            spec.mtp_info_write_slots.mutable_data_ptr<int32_t>()[i] = static_cast<int32_t>(plan.write_slot);
            auto *stop = spec.stop_token_ids.mutable_data_ptr<int32_t>() + i * 2;
            stop[0] = static_cast<int32_t>(plan.stop_id);
            stop[1] = static_cast<int32_t>(plan.stop_padding);
            if (plan.read_count < 0 || plan.read_count >= spec.mtp_info_read_rows.numel()) bad_plan();
            auto *rows = destination<int32_t>(spec.mtp_info_read_rows, at.query, plan.read_count + 1);
            std::iota(rows, rows + plan.read_count, plan.read_start);
            rows[plan.read_count] = static_cast<int32_t>(plan.read_padding);
        }
    }
}

struct GoldenSpan {
    const std::vector<int64_t> *tokens;
    int64_t offset, count;
};

void write_golden(const std::vector<GoldenSpan> &spans, torch::Tensor &tensor) {
    std::fill_n(tensor.mutable_data_ptr<int32_t>(), tensor.numel(), int32_t{-1});
    for (const auto &span : spans) {
        if (span.count < 0 || span.count > static_cast<int64_t>(span.tokens->size())) bad_plan();
        for (int64_t i = 0; i < span.count;) {
            // Send just the selected prefix, keeping very wide verification batches bounded.
            const auto n = std::min<int64_t>(span.count - i, 1024);
            const auto first = span.tokens->begin() + i;
            const auto reply = array_call("token_ids", Values(first, first + n));
            if (reply[0] == 18 || reply[0] == 19) {
                if (reply.size() != 2 || reply[1] < 0 || reply[1] >= n) bad_plan();
                token_error(first[reply[1]]);
            }
            expect(reply, 1);
            std::copy_n(first, n, destination<int32_t>(tensor, span.offset + i, n));
            i += n;
        }
    }
}

void copy_inputs(SamplerInputs &prepared) {
    auto &driver = *prepared.driver;
    deepinfer::copy_streams::Tensors sources;
    std::vector<torch::Tensor *> destinations;
    auto copy_to_device = [&]<typename T>(T &field) {
        torch::Tensor *tensor;
        if constexpr (std::is_same_v<T, torch::Tensor>) {
            tensor = &field;
        } else {
            if (!field)
                return;
            tensor = &*field;
        }
        sources.emplace_back(*tensor);
        destinations.push_back(tensor);
    };
    copy_to_device(prepared.selected_token_indices);
    copy_to_device(prepared.selected_prompt_indices);
    copy_to_device(driver.kernel.sample_positions);
    copy_to_device(driver.kernel.logits.temperatures);
    copy_to_device(driver.kernel.logits.top_ps);
    copy_to_device(driver.kernel.logits.top_ks);
    copy_to_device(driver.kernel.seq_seeds);
    copy_to_device(driver.golden_output);

    if (driver.prefill) {
        auto &prefill = *driver.prefill;
        copy_to_device(prefill.prompt_logprobs.prompt_tokens);
        copy_to_device(prefill.prompt_logprobs.logits.temperatures);
        copy_to_device(prefill.prompt_logprobs.logits.top_ps);
        copy_to_device(prefill.prompt_logprobs.logits.top_ks);
    } else {
        auto &decode = *prepared.decode;
        copy_to_device(decode.mtp_first_token_positions);
        copy_to_device(decode.mtp_seqlens_q);
        if (driver.speculative) {
            copy_to_device(driver.speculative->mtp_info_read_rows);
            copy_to_device(driver.speculative->mtp_info_write_slots);
            copy_to_device(driver.speculative->stop_token_ids);
        }
    }

    auto copied = deepinfer::copy_streams::to_device(sources);
    for (size_t i = 0; i < destinations.size(); ++i) {
        *destinations[i] = std::move(copied[i]);
    }
}

} // namespace

SamplerInputs prepare_sampler_inputs(const std::vector<SequenceMetadata *> &seq_metadata_list, int max_mtp_tokens,
    YocoPrefillTruncationMode yoco_prefill_truncation_mode, int yoco_prefill_keep_tokens, SchedulerOutputs *scheduler_outputs) {
    py::gil_scoped_release release;
    const bool is_prompt = !seq_metadata_list.empty() && seq_metadata_list.front() && seq_metadata_list.front()->is_prompt;
    const bool compact = yoco_prefill_truncation_mode == YocoPrefillTruncationMode::COMPACT;
    const int nextn = init(seq_metadata_list, max_mtp_tokens, is_prompt, compact, yoco_prefill_keep_tokens);
    const auto *flops_estimator = scheduler_outputs ? scheduler_outputs->flops_estimator.get() : nullptr;
    int64_t attn_flops = 0, total_flops = 0;
    Sizes sizes;
    for (const auto *seq_metadata : seq_metadata_list) {
        validate_header(seq_metadata, is_prompt);
        if (flops_estimator) {
            const auto [attn, total] = flops_estimator->calc_flops(seq_metadata->seqlen_q, seq_metadata->seqlen_k, is_prompt,
                is_prompt ? seq_metadata->seq_data->get_len() : -1, is_prompt ? seq_metadata->swa_valid_start : 0);
            attn_flops += attn;
            total_flops += total;
        }
        count(seq_metadata, sizes);
    }
    if (flops_estimator) {
        scheduler_outputs->attn_tflops = attn_flops / 1e12;
        scheduler_outputs->total_tflops = total_flops / 1e12;
    }

    auto prepared = allocate_inputs(seq_metadata_list.size(), sizes, is_prompt, nextn);
    std::vector<GoldenSpan> golden;
    Offsets at;
    for (size_t i = 0; i < seq_metadata_list.size(); ++i) {
        const auto *seq = seq_metadata_list[i];
        const auto plan = layout(seq, at, nextn, compact, yoco_prefill_keep_tokens);
        write_row(prepared, *seq, i, at, plan);
        if (plan.has_golden) {
            if (!seq->golden_token) bad_plan();
            golden.push_back({&*seq->golden_token, at.sample, plan.golden_count});
        }
        at = plan.next;
    }
    if (!golden.empty()) {
        auto &tensor = prepared.driver->golden_output.emplace(torch::empty({sizes.samples}, pinned(torch::kInt32)));
        write_golden(golden, tensor);
    }
    if (at.sample != sizes.samples || at.prompt != sizes.prompts ||
        (is_prompt && prepared.driver->prefill->eos_suppression_rows.size() != static_cast<size_t>(sizes.suppressions)))
        bad_plan();
    copy_inputs(prepared);
    return prepared;
}

py::object prepare_so_rows(const py::list &seq_metadata_list) {
    Values statuses;
    statuses.reserve(seq_metadata_list.size());
    for (const py::handle item : seq_metadata_list)
        statuses.push_back(item.cast<const SequenceMetadata &>().so_status);
    std::vector<std::pair<size_t, py::handle>> active;
    size_t base = 0;
    do {
        const auto length = std::min<size_t>(statuses.size() - base, 1024);
        const auto first = statuses.begin() + base;
        const auto rows = array_call("so", Values(first, first + length));
        if (rows[0] != 0) bad_plan();
        for (size_t i = 1; i < rows.size(); ++i) {
            if (rows[i] < 0 || static_cast<size_t>(rows[i]) >= length) bad_plan();
            const auto row = base + static_cast<size_t>(rows[i]);
            active.emplace_back(row, seq_metadata_list[row]);
        }
        base += length;
    } while (base < statuses.size());
    if (active.empty()) return py::none();
    return py::make_tuple(py::cast(active), py::cast(statuses));
}
