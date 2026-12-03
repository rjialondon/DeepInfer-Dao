#pragma once

#include <torch/extension.h>

#include "../utils/lockable.hpp"
#include "_sequence_transport.hpp"
#include "block_allocator.hpp"
#include "sequence.hpp"

#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/time.h>
#include <vector>

enum class AllocStatus {
    OK,
    LATER,
    NEVER,
};

namespace deepinfer::block_manager_dao {

using Reply = std::vector<int64_t>;
namespace wire = deepinfer::sequence_dao::detail;

[[noreturn]] inline void bad_plan() { throw std::runtime_error("BlockManager Dao: malformed plan"); }

inline int as_int(int64_t v) {
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) bad_plan();
    return static_cast<int>(v);
}

inline int timeout_ms() {
    const char *setting = std::getenv("DEEPINFER_DAO_BLOCK_MANAGER_TIMEOUT_MS");
    if (!setting || !*setting) return 120000;
    std::string_view text(setting);
    int value;
    const auto result = std::from_chars(text.begin(), text.end(), value);
    if (result.ec != std::errc{} || result.ptr != text.end() || value < 1)
        throw std::invalid_argument("BlockManager Dao: expected a positive timeout in milliseconds");
    return value;
}

inline wire::Session &session() {
    thread_local wire::Session current("DEEPINFER_DAO_BLOCK_MANAGER_DRIVER", "_block_manager_driver.dao", timeout_ms());
    return current;
}

template <class Arguments>
inline Reply request_plan(std::string_view operation, const Arguments &arguments) {
    auto frame = wire::request(operation, arguments);
    auto &worker = session();
    try {
        return worker.exchange(frame);
    } catch (const std::runtime_error &) {
        // Requests describe a pure operation on the supplied native state. A lost
        // response can be recomputed once before the caller performs any writes.
        return worker.exchange(frame);
    }
}

inline void check(int64_t status, int detail = 0) {
    switch (status) {
    case 0: return;
    case 1: {
        const auto message = TORCH_CHECK_MSG(block_id > 0 && block_id < num_blocks, "");
        TORCH_CHECK(false, message);
    }
    case 2: TORCH_CHECK(false, "block is not allocated");
    case 3: TORCH_CHECK(false, "insufficient free blocks");
    case 4: TORCH_CHECK(false, "allocator returned an unavailable block");
    case 5: TORCH_CHECK(false, "still some blocks in use when reset");
    case 6: TORCH_CHECK(false, "status ", detail);
    case 7: TORCH_CHECK(false, "Block table not empty");
    case 8: TORCH_CHECK(false, "state already allocated");
    case 9: TORCH_CHECK(false, "can never allocate ", detail, " blocks");
    default: bad_plan();
    }
}

inline int scalar(std::string_view operation, std::initializer_list<int64_t> args, int detail = 0) {
    auto reply = request_plan(operation, args);
    if (reply.size() != 2) bad_plan();
    check(reply[0], detail);
    return as_int(reply[1]);
}

} // namespace deepinfer::block_manager_dao

inline double get_timestamp_ms() {
    using namespace deepinfer::block_manager_dao;
    struct timeval tp;
    gettimeofday(&tp, NULL);
    auto reply = request_plan("clock", std::initializer_list<int64_t>{tp.tv_sec, tp.tv_usec});
    if (reply.size() != 2) bad_plan();
    check(reply[0]);
    return std::bit_cast<double>(reply[1]);
}

struct BlockManager : public deepinfer::Lockable {
    BlockManager(int _num_blocks, const std::string &allocator = "freelist")
        : num_blocks(_num_blocks), allocator_(make_block_allocator(_num_blocks, allocator)), ref_counts_(_num_blocks),
          num_free_blocks_(deepinfer::block_manager_dao::scalar("new", {_num_blocks})) {}
    BlockManager(const BlockManager &) = delete;
    BlockManager &operator=(const BlockManager &) = delete;
    BlockManager(BlockManager &&) = delete;

    void reset() {
        with_lock([&] { deepinfer::block_manager_dao::scalar("reset", {num_blocks, num_free_blocks_}); });
    }

    AllocStatus can_allocate_nolock(int to_allocate_blocks) {
        return static_cast<AllocStatus>(deepinfer::block_manager_dao::scalar("can", {num_blocks, num_free_blocks_, to_allocate_blocks}));
    }

    void allocate_batch_nolock(int *result, int count) {
        auto plan = prepare_claim(count);
        allocator_->allocate_batch(result, count);
        claim_blocks({result, static_cast<size_t>(count)}, plan);
    }

    std::vector<int> allocate_nolock(int to_allocate_blocks) {
        auto plan = prepare_claim(to_allocate_blocks);
        std::vector<int> table(to_allocate_blocks);
        allocator_->allocate_batch(table.data(), to_allocate_blocks);
        claim_blocks(table, plan);
        return table;
    }

    void free_blocks_nolock(const std::vector<int> &block_ids) { update_refs("free", block_ids); }
    void free_blocks(const std::vector<int> &block_ids) { with_lock([&] { free_blocks_nolock(block_ids); }); }
    void pin_blocks_nolock(const std::vector<int> &block_ids) { update_refs("pin", block_ids); }
    void pin_blocks(const std::vector<int> &block_ids) { with_lock([&] { pin_blocks_nolock(block_ids); }); }
    void pin_block(int block_id) { with_lock([&] { pin_single_nolock(block_id); }); }

    bool can_allocate_single_nolock() { return deepinfer::block_manager_dao::scalar("can_single", {num_free_blocks_}); }

    int allocate_single_nolock() {
        int result;
        allocate_batch_nolock(&result, 1);
        return result;
    }

    int allocate_next_nolock(int last) {
        deepinfer::block_manager_dao::scalar("next", {num_blocks, num_free_blocks_, last, ref(last)});
        auto plan = prepare_claim(1);
        int result = allocator_->allocate_next(last);
        claim_blocks({&result, 1}, plan);
        return result;
    }

    void free_single_nolock(int block_id) { update_refs("free", {&block_id, 1}); }
    void pin_single_nolock(int block_id) { update_refs("pin", {&block_id, 1}); }
    bool is_shared_nolock(int block_id) const {
        return deepinfer::block_manager_dao::scalar("shared", {num_blocks, block_id, ref(block_id)});
    }
    int get_num_free_blocks() { return num_free_blocks_; }
    void lock() { lock_(); }
    void unlock() { unlock_(); }

    int num_blocks;

private:
    int ref(int id) const { return static_cast<size_t>(id) < ref_counts_.size() ? ref_counts_[id] : 0; }

    template <class Action>
    void with_lock(Action action) {
        lock();
        try {
            action();
        } catch (const c10::Error &) {
            // Original checked operations leave their acquired mutex with the caller.
            throw;
        } catch (...) {
            unlock();
            throw;
        }
        unlock();
    }

    struct Claim {
        int first, limit, expected_ref, replacement_ref, error, remaining;
    };

    Claim prepare_claim(int count) const {
        using namespace deepinfer::block_manager_dao;
        auto plan = request_plan("claim", std::initializer_list<int64_t>{num_blocks, num_free_blocks_, count});
        if (plan.empty()) bad_plan();
        check(plan[0]);
        if (plan.size() != 7 || plan[1] < 0 || plan[5] != 4) bad_plan();
        return {as_int(plan[1]), as_int(plan[2]), as_int(plan[3]), as_int(plan[4]), as_int(plan[5]), as_int(plan[6])};
    }

    // Dao supplies the bounds, compare-and-set values, failure, and final water
    // mark before entering the allocator. This commit needs no further exchanges.
    void claim_blocks(std::span<const int> ids, const Claim &plan) {
        for (int id : ids) {
            if (id < plan.first || id >= plan.limit || static_cast<size_t>(id) >= ref_counts_.size() || ref_counts_[id] != plan.expected_ref)
                deepinfer::block_manager_dao::check(plan.error);
            ref_counts_[id] = plan.replacement_ref;
        }
        num_free_blocks_ = plan.remaining;
    }

    void update_refs(std::string_view operation, std::span<const int> ids) {
        using namespace deepinfer::block_manager_dao;
        std::vector<int64_t> input{num_blocks, num_free_blocks_};
        input.reserve(2 + ids.size() * 2);
        for (int id : ids) {
            input.push_back(id);
            input.push_back(ref(id));
        }
        auto plan = request_plan(operation, input);
        if (plan.empty() || (plan.size() - 1) % 3 != 0) bad_plan();
        // Execute the accepted prefix in order, including the exact array slices
        // passed to the native allocator. Failure can occur after earlier writes.
        for (size_t pos = 1; pos < plan.size(); pos += 3) {
            int a = as_int(plan[pos + 1]);
            int b = as_int(plan[pos + 2]);
            switch (plan[pos]) {
            case 1:
                ref_counts_.at(a) = b;
                break;
            case 2:
                if (a < 0 || b <= 0 || static_cast<size_t>(a) + b > ids.size()) bad_plan();
                allocator_->free_batch(ids.data() + a, b);
                break;
            case 3:
                num_free_blocks_ = a;
                break;
            default:
                bad_plan();
            }
        }
        check(plan[0]);
    }

    std::unique_ptr<FreeBlockAllocator> allocator_;
    std::vector<int> ref_counts_;
    int num_free_blocks_;
};

struct BlockManagerMutexAcquire {
    BlockManagerMutexAcquire(std::shared_ptr<BlockManager> &_block_manager, std::shared_ptr<BlockManager> &_state_manager)
        : block_manager(_block_manager), state_manager(_state_manager) {
        if (state_manager) {
            state_manager->lock();
        }
        block_manager->lock();
    }
    BlockManagerMutexAcquire(const BlockManagerMutexAcquire &) = delete;
    BlockManagerMutexAcquire(BlockManagerMutexAcquire &&) = delete;
    ~BlockManagerMutexAcquire() {
        block_manager->unlock();
        if (state_manager) {
            state_manager->unlock();
        }
    }

    void allocate_seq(Sequence &seq) {
        using namespace deepinfer::block_manager_dao;
        auto plan = request_plan("seq_alloc", std::initializer_list<int64_t>{state_manager != nullptr});
        if (plan.empty()) bad_plan();
        check(plan[0]);
        for (size_t i = 1; i < plan.size(); ++i) {
            switch (plan[i]) {
            case 1: seq.cache.block_table = block_manager->allocate_nolock(seq.get_num_blocks()); break;
            case 2:
                if (!state_manager) bad_plan();
                seq.cache.state_id = state_manager->allocate_single_nolock();
                break;
            default: bad_plan();
            }
        }
    }

    bool try_allocate_seq(Sequence &seq) {
        using namespace deepinfer::block_manager_dao;
        int status = static_cast<int>(seq.schedule.status);
        scalar("seq_check", {seq.schedule.status == SequenceStatus::WAITING, seq.cache.block_table.empty(),
                             state_manager != nullptr, seq.cache.state_id}, status);
        int count = seq.get_num_blocks();
        bool can = scalar("seq_try", {block_manager->num_blocks, block_manager->get_num_free_blocks(), count,
                                      state_manager != nullptr, state_manager ? state_manager->get_num_free_blocks() : 0}, count);
        if (can) allocate_seq(seq);
        return can;
    }

    std::shared_ptr<BlockManager> &block_manager;
    std::shared_ptr<BlockManager> &state_manager;
};
