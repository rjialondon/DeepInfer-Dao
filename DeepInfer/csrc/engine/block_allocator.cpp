#include "block_allocator.hpp"
#include "_sequence_transport.hpp"

#include <c10/util/Exception.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace wire = deepinfer::sequence_dao::detail;

[[noreturn]] void bad_reply() {
    throw std::runtime_error("Block allocator Dao: malformed furnace reply");
}

// The two checks without explicit messages use PyTorch's own formatting.
void check_operation(int64_t status) {
    switch (status) {
    case 0: return;
    case 1: TORCH_CHECK(false, "no free blocks");
    case 5: {
        const auto message = TORCH_CHECK_MSG(block.order == -1 && block.next == 0 && block.prev == 0, "");
        TORCH_CHECK(false, message);
    }
    case 6: TORCH_CHECK(false, "not a free block head");
    case 7: {
        const auto message = TORCH_CHECK_MSG(order >= 0 && count > 0 && count <= (1 << order), "");
        TORCH_CHECK(false, message);
    }
    default: bad_reply();
    }
}

int exchange_timeout() {
    const char *setting = std::getenv("DEEPINFER_DAO_BLOCK_ALLOCATOR_TIMEOUT_MS");
    if (!setting || !*setting) return 120000;
    std::string_view text(setting);
    int value;
    auto parsed = std::from_chars(text.begin(), text.end(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.end() || value < 1)
        throw std::invalid_argument("Block allocator Dao: expected a positive timeout in milliseconds");
    return value;
}

class DaoBlockAllocator final : public FreeBlockAllocator {
public:
    DaoBlockAllocator(int n, const std::string &allocator)
        : history_limit_(std::max<size_t>(1024, static_cast<size_t>(std::max(n, 1)) * 16)) {
        int mode = allocator == "freelist" ? 0 : allocator == "buddy" ? 1 : -1;
        checkpoint_ = wire::request("new", std::array{n, mode});
        auto reply = session_.exchange(checkpoint_);
        if (reply.size() != 1) bad_reply();
        switch (reply.front()) {
        case 0:
            live_.resize(n);
            return;
        case 2: TORCH_CHECK(false, "GPU blocks 太少了: ", n);
        case 3: TORCH_CHECK(false, "unknown block allocator: ", allocator);
        case 4: TORCH_CHECK(false, "blocks 数量太多了");
        default: bad_reply();
        }
    }

    void allocate_batch(int *result, int count) override {
        if (count <= 0) return;
        auto reply = run(wire::request("batch", std::array{count}), count);
        // A failed allocation can still write a prefix of the caller's buffer.
        std::copy(reply.begin() + 1, reply.end(), result);
        for (size_t i = 1; i < reply.size(); ++i) mark_live(reply[i], true);
        check_operation(reply.front());
    }

    int allocate_next(int last) override {
        auto reply = run(wire::request("next", std::array{last}), 1);
        check_operation(reply.front());
        mark_live(reply[1], true);
        return static_cast<int>(reply[1]);
    }

    void free_batch(const int *ids, int count) override {
        if (count <= 0) return;
        std::span blocks(ids, static_cast<size_t>(count));
        auto frame = wire::request("free", blocks);
        if (deferred_ && defer_free(frame, blocks)) return;
        int64_t status;
        try {
            status = run(frame, 0).front();
        } catch (const std::runtime_error &) {
            // BlockManager decrements its reference counts before calling free.
            // A confirmed live block can be returned locally during a furnace
            // outage. The next allocation must replay this release first.
            session_.close();
            if (defer_free(frame, blocks)) return;
            throw;
        }
        // A rejected free may already have changed the pool. Only freshly
        // allocated IDs are safe to acknowledge during a communications outage.
        for (int id : blocks) mark_live(id, false);
        check_operation(status);
    }

private:
    struct Entry {
        std::string frame;
        int64_t status;
    };

    void mark_live(int64_t id, bool value) {
        if (id > 0 && static_cast<uint64_t>(id) < live_.size()) live_[id] = value;
    }

    bool defer_free(std::string &frame, std::span<const int> blocks) {
        // Reserve the log entry before changing any ownership bits.
        history_.emplace_back();
        size_t i = 0;
        for (; i < blocks.size(); ++i) {
            int id = blocks[i];
            if (id <= 0 || static_cast<size_t>(id) >= live_.size() || !live_[id]) break;
            live_[id] = false;
        }
        if (i != blocks.size()) {
            while (i > 0) live_[blocks[--i]] = true;
            history_.pop_back();
            return false;
        }
        auto &entry = history_.back();
        entry.frame.swap(frame);
        entry.status = 0;
        history_bytes_ += sizeof(Entry) + entry.frame.size();
        deferred_ = true;
        return true;
    }

    void restore() {
        try {
            auto reply = session_.exchange(checkpoint_);
            if (reply.size() != 1 || reply.front() != 0) bad_reply();
            for (const auto &entry : history_) {
                reply = session_.exchange(entry.frame);
                if (reply.empty() || reply.front() != entry.status) bad_reply();
            }
            deferred_ = false;
        } catch (...) {
            session_.close();
            throw;
        }
    }

    // The furnace owns the strategy. Keep a bounded recovery log in the native
    // object so a fork or a broken pipe can restart from its last confirmed state.
    // Discarding a failed stream also discards any unacknowledged operation.
    void checkpoint() {
        auto reply = session_.exchange("[\"snapshot\"]\n");
        if (reply.size() < 3 || reply.front() != 0) bad_reply();
        checkpoint_ = wire::request("restore", std::span(reply).subspan(1));
        history_.clear();
        history_bytes_ = 0;
    }

    std::vector<int64_t> run(std::string frame, int expected) {
        if (!session_.connected()) restore();
        if (history_bytes_ >= history_limit_) checkpoint();
        history_.push_back({std::move(frame), 0});
        try {
            auto &entry = history_.back();
            auto reply = session_.exchange(entry.frame);
            if (reply.empty()) bad_reply();
            const auto status = reply.front();
            if (status != 0 && status != 1 && status != 5 && status != 6 && status != 7) bad_reply();
            const auto written = reply.size() - 1;
            if (written > static_cast<size_t>(expected) ||
                (status == 0 && written != static_cast<size_t>(expected))) bad_reply();
            for (size_t i = 1; i < reply.size(); ++i) {
                if (reply[i] < std::numeric_limits<int>::min() || reply[i] > std::numeric_limits<int>::max()) bad_reply();
            }
            entry.status = status;
            history_bytes_ += sizeof(Entry) + entry.frame.size();
            return reply;
        } catch (...) {
            history_.pop_back();
            session_.close();
            throw;
        }
    }

    wire::Session session_{"DEEPINFER_DAO_BLOCK_ALLOCATOR_DRIVER", "_block_allocator_driver.dao", exchange_timeout()};
    std::string checkpoint_;
    std::vector<Entry> history_;
    std::vector<bool> live_;  // One bit per ID. Allocation order belongs to Dao.
    bool deferred_ = false;
    size_t history_bytes_ = 0;
    const size_t history_limit_;
};

} // namespace

std::unique_ptr<FreeBlockAllocator> make_block_allocator(int n, const std::string &allocator) {
    return std::make_unique<DaoBlockAllocator>(n, allocator);
}
