#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <deque>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <exception>
#include <filesystem>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/socket.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char **environ;
#endif

#include <torch/csrc/distributed/c10d/Types.hpp>
#include "sequence.hpp"

namespace deepinfer::mtp_dao {

inline std::string bytes_hex(const std::string &s) {
    constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 15]);
    }
    return out;
}

inline std::string wide(double v) {
    constexpr char digits[] = "0123456789abcdef";
    uint64_t bits = std::bit_cast<uint64_t>(v);
    std::string out(16, '0');
    for (size_t i = 16; i > 0; --i) {
        out[i - 1] = digits[bits & 15];
        bits >>= 4;
    }
    return out;
}

inline int nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    throw std::runtime_error("MTP Dao: invalid hexadecimal response");
}

inline double read_wide(const std::string &v) {
    if (v.size() != 16) throw std::runtime_error("MTP Dao: incomplete binary64 response");
    uint64_t bits = 0;
    for (char c : v) bits = (bits << 4) | static_cast<unsigned>(nibble(c));
    return std::bit_cast<double>(bits);
}

inline std::string text_error(const std::string &hex) {
    if (hex.size() % 2) throw std::runtime_error("MTP Dao: incomplete error response");
    std::string msg;
    for (size_t i = 0; i < hex.size(); i += 2)
        msg.push_back(static_cast<char>(16 * nibble(hex[i]) + nibble(hex[i + 1])));
    return msg;
}

struct Socket {
    int fd = -1;
    Socket() = default;
    explicit Socket(int fd) : fd(fd) {}
    Socket(const Socket &) = delete;
    Socket &operator=(const Socket &) = delete;
    ~Socket() { if (fd >= 0) ::close(fd); }
    void isolate() {
        if (fd < 3) {
            int next = fcntl(fd, F_DUPFD_CLOEXEC, 3);
            if (next < 0) throw std::runtime_error("MTP Dao: could not isolate socket descriptor");
            ::close(fd);
            fd = next;
        } else if (fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) {
            throw std::runtime_error("MTP Dao: could not set close-on-exec");
        }
    }
};

inline void spawn_check(int code) {
    if (code) throw std::runtime_error(std::string("MTP Dao: posix_spawn: ") + std::strerror(code));
}

struct FileActions {
    posix_spawn_file_actions_t value;
    FileActions() { spawn_check(posix_spawn_file_actions_init(&value)); }
    FileActions(const FileActions &) = delete;
    ~FileActions() { posix_spawn_file_actions_destroy(&value); }
};

class Channel {
public:
    Channel() : owner_(getpid()) {
        const char *host = std::getenv("DEEPINFER_DAO_MTP_HOST");
        std::filesystem::path script = (host && *host)
            ? std::filesystem::path(host)
            : std::filesystem::path(__FILE__).parent_path() / "_mtp_host.py";
        if (!std::filesystem::is_regular_file(script))
            throw std::runtime_error("MTP Dao: cannot locate _mtp_host.py; set DEEPINFER_DAO_MTP_HOST");
        std::string path = std::filesystem::absolute(script).string();
        int pair[2];
        int type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
        type |= SOCK_CLOEXEC;
#endif
        if (socketpair(AF_UNIX, type, 0, pair) < 0)
            throw std::runtime_error("MTP Dao: socketpair failed");
        client_.fd = pair[0];
        Socket child(pair[1]);
        client_.isolate();
        child.isolate();
#ifdef SO_NOSIGPIPE
        int on = 1;
        if (setsockopt(client_.fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)) < 0)
            throw std::runtime_error("MTP Dao: could not suppress SIGPIPE");
#endif
        FileActions actions;
        spawn_check(posix_spawn_file_actions_adddup2(&actions.value, child.fd, STDIN_FILENO));
        spawn_check(posix_spawn_file_actions_adddup2(&actions.value, child.fd, STDOUT_FILENO));
        spawn_check(posix_spawn_file_actions_addclose(&actions.value, child.fd));
        spawn_check(posix_spawn_file_actions_addclose(&actions.value, client_.fd));
        char python[] = "python3", isolate[] = "-I", no_cache[] = "-B";
        char *args[] = {python, isolate, no_cache, path.data(), nullptr};
#ifdef __APPLE__
        char **env = *_NSGetEnviron();
#else
        char **env = ::environ;
#endif
        spawn_check(posix_spawnp(&pid_, python, &actions.value, nullptr, args, env));
    }
    Channel(const Channel &) = delete;
    Channel &operator=(const Channel &) = delete;
    ~Channel() { close(); }

    void send(std::string line) {
        if (owner_ != getpid()) throw std::runtime_error("MTP Dao: cannot use an inherited live channel after fork");
        if (client_.fd < 0) throw std::runtime_error("MTP Dao: broker channel is closed");
        line.push_back('\n');
        size_t offset = 0;
        while (offset < line.size()) {
#ifdef MSG_NOSIGNAL
            constexpr int flags = MSG_NOSIGNAL;
#else
            constexpr int flags = 0;
#endif
            ssize_t size = ::send(client_.fd, line.data() + offset, line.size() - offset, flags);
            if (size < 0 && errno == EINTR) continue;
            if (size <= 0) fail("broker connection closed while sending");
            offset += static_cast<size_t>(size);
        }
    }

    std::string receive() {
        for (;;) {
            auto newline = pending_.find('\n');
            if (newline != std::string::npos) {
                std::string line = pending_.substr(0, newline);
                pending_.erase(0, newline + 1);
                if (line.rfind("error ", 0) == 0) fail(text_error(line.substr(6)));
                return line;
            }
            char block[16384];
            ssize_t n = ::recv(client_.fd, block, sizeof(block), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("broker connection closed while receiving");
            pending_.append(block, static_cast<size_t>(n));
        }
    }

    void abort_schedule() noexcept {
        // Keep the native caller's exception, even when the broker itself failed.
        try {
            send("abort");
            if (receive() != "aborted") close();
        } catch (...) { close(); }
    }
    void command(const std::string &line) {
        send(line);
        if (receive() != "ok") fail("missing acknowledgement");
    }

private:
    [[noreturn]] void fail(const std::string &why) {
        close();
        throw std::runtime_error("MTP Dao: " + why);
    }
    bool wait_briefly() noexcept {
        for (int trial = 0; trial != 100; ++trial) {
            auto r = ::waitpid(pid_, nullptr, WNOHANG);
            if (r == pid_ || (r < 0 && errno == ECHILD)) return true;
            if (r < 0 && errno == EINTR) continue;
            ::poll(nullptr, 0, 10);
        }
        return false;
    }
    void close() noexcept {
        if (pid_ <= 0 || owner_ != getpid()) return;
        if (client_.fd >= 0) {
            ::shutdown(client_.fd, SHUT_RDWR);
            ::close(client_.fd);
            client_.fd = -1;
        }
        // EOF normally lets the broker close its furnace. A broken broker cannot
        // strand a child or block destruction forever.
        if (!wait_briefly()) {
            ::kill(pid_, SIGTERM);
            if (!wait_briefly()) {
                ::kill(pid_, SIGKILL);
                while (::waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
            }
        }
        pid_ = -1;
    }

    Socket client_;
    pid_t pid_ = -1;
    pid_t owner_;
    std::string pending_;
};

inline size_t count(std::istringstream &in) {
    long long n;
    if (!(in >> n) || n < 0 || n > std::numeric_limits<int>::max())
        throw std::runtime_error("MTP Dao: invalid vector length");
    return static_cast<size_t>(n);
}
template <class T> std::vector<T> read_values(std::istringstream &in) {
    size_t n = count(in);
    std::vector<T> v;
    for (size_t i = 0; i < n; ++i) {
        if constexpr (std::is_same_v<T, double>) {
            std::string field;
            if (!(in >> field)) throw std::runtime_error("MTP Dao: missing binary64 field");
            v.push_back(read_wide(field));
        } else {
            int field;
            if (!(in >> field)) throw std::runtime_error("MTP Dao: missing integer field");
            v.push_back(field);
        }
    }
    in >> std::ws;
    if (!in.eof()) throw std::runtime_error("MTP Dao: trailing vector fields");
    return v;
}

template <class T> std::string values(const std::vector<T> &v) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "values " << v.size();
    for (auto x : v) {
        if constexpr (std::is_same_v<T, double>) out << ' ' << wide(x);
        else out << ' ' << x;
    }
    return out.str();
}

} // namespace deepinfer::mtp_dao


namespace deepinfer::mtp_dao {

// The estimator objects are value types. Each copy starts with an independent
// Dao snapshot, including the ring positions and both levels of median state.
inline std::unique_ptr<Channel> copy_channel(const std::unique_ptr<Channel>& source) {
    if (!source) return {};
    source->send("dump");
    auto snapshot=source->receive();
    if (snapshot.rfind("state ",0)!=0 || snapshot.size()==6)
        throw std::runtime_error("MTP Dao: missing estimator state");
    auto copy=std::make_unique<Channel>();
    copy->command("load " + snapshot.substr(6));
    return copy;
}

class EstimatorSession {
public:
    EstimatorSession() = default;
    EstimatorSession(const EstimatorSession& other) {
        std::lock_guard lock(other.mutex_);
        channel_ = copy_channel(other.channel_);
    }
    EstimatorSession& operator=(const EstimatorSession& other) {
        if (this != &other) {
            std::scoped_lock lock(mutex_, other.mutex_);
            channel_ = copy_channel(other.channel_);
        }
        return *this;
    }
    EstimatorSession(EstimatorSession&& other) {
        std::lock_guard lock(other.mutex_);
        channel_ = std::move(other.channel_);
    }
    EstimatorSession& operator=(EstimatorSession&& other) {
        if (this != &other) {
            std::scoped_lock lock(mutex_, other.mutex_);
            channel_ = std::move(other.channel_);
        }
        return *this;
    }
    void update(const std::string& op) {
        std::lock_guard lock(mutex_);
        if (!channel_) channel_ = std::make_unique<Channel>();
        channel_->command(op);
    }
    std::optional<double> read(const char* op) const {
        std::lock_guard lock(mutex_);
        if (!channel_) return std::nullopt;
        channel_->send(op);
        const auto reply=channel_->receive();
        if (reply=="none") return std::nullopt;
        if (reply.rfind("value ",0)!=0)
            throw std::runtime_error("MTP Dao: missing estimator value");
        return read_wide(reply.substr(6));
    }
private:
    mutable std::mutex mutex_;
    std::unique_ptr<Channel> channel_;
};

} // namespace deepinfer::mtp_dao

class SamplerRuntimeEstimator {
public:
    void update(double value_ms) {
        session_.update("est_sampler_update " + deepinfer::mtp_dao::wide(value_ms));
    }
    std::optional<double> get() const { return session_.read("est_sampler_get"); }
private:
    deepinfer::mtp_dao::EstimatorSession session_;
};

class ForwardRuntimeEstimator {
public:
    void update(int graph_size, double normalized_residual) {
        session_.update("est_forward_update " + std::to_string(graph_size) + " " +
                        deepinfer::mtp_dao::wide(normalized_residual));
    }
    double get() const { return session_.read("est_forward_get").value_or(0.0); }
private:
    deepinfer::mtp_dao::EstimatorSession session_;
};

class MTPVarlen {
public:
    MTPVarlen() = default;
    MTPVarlen(const MTPVarlen &other) {
        std::lock_guard lock(other.mutex_);
        curve_ = other.curve_;
        channel_ = deepinfer::mtp_dao::copy_channel(other.channel_);
    }
    MTPVarlen(MTPVarlen &&other) {
        std::lock_guard lock(other.mutex_);
        other.reject_reentry();
        channel_ = std::move(other.channel_);
        curve_ = std::move(other.curve_);
    }
    MTPVarlen &operator=(const MTPVarlen &other) {
        if (this != &other) { MTPVarlen copy(other); *this = std::move(copy); }
        return *this;
    }
    MTPVarlen &operator=(MTPVarlen &&other) {
        if (this != &other) {
            std::scoped_lock lock(mutex_, other.mutex_);
            reject_reentry();
            other.reject_reentry();
            channel_ = std::move(other.channel_);
            curve_ = std::move(other.curve_);
        }
        return *this;
    }

    // The host retains the vector owning the reference exposed by pybind.
    const std::vector<std::pair<int, float>> &get_decode_perf_curve() const { return curve_; }

    void set_dp_sync_algorithm(std::string algorithm) {
        std::lock_guard lock(mutex_);
        connection().command("algo x" + deepinfer::mtp_dao::bytes_hex(algorithm));
    }

    void set_decode_perf_curve(std::vector<std::pair<int, float>> curve) {
        std::lock_guard lock(mutex_);
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "curve " << curve.size();
        for (const auto &[q, ms] : curve) out << ' ' << q << ' ' << deepinfer::mtp_dao::wide(ms);
        connection().command(out.str());
        curve_ = std::move(curve);
    }

    void update_runtime(int num_seqs, int graph_size, double forward_ms, double sampler_ms) {
        std::lock_guard lock(mutex_);
        connection().command("update " + std::to_string(num_seqs) + " " + std::to_string(graph_size) + " " +
            deepinfer::mtp_dao::wide(forward_ms) + " " + deepinfer::mtp_dao::wide(sampler_ms));
    }

    template <class AllReduce, class AllGather>
    void schedule(const std::vector<std::shared_ptr<Sequence>> &scheduled, bool prev_step_is_decode, std::vector<int> &seqlens_q,
                  AllReduce &&allreduce, AllGather &&allgather) const {
        using namespace deepinfer::mtp_dao;
        std::lock_guard lock(mutex_);
        seqlens_q.clear();
        seqlens_q.reserve(scheduled.size());
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "schedule " << int(prev_step_is_decode) << ' ' << scheduled.size();
        for (const auto &seq : scheduled) {
            const auto &m = seq->mtp;
            out << ' ' << m.schedule_cnt << ' ' << m.process_cnt << ' ' << int(m.has_draft_info) << ' ' << m.draft_tokens.size();
            for (auto token : m.draft_tokens) out << ' ' << token;
            for (auto rates : {&m.accept_rates, &m.prev_accept_rates}) {
                out << ' ' << rates->size();
                for (float rate : *rates) out << ' ' << wide(rate);
            }
        }
        auto &host = connection();
        host.send(out.str());
        for (;;) {
            std::istringstream reply(host.receive());
            reply.imbue(std::locale::classic());
            std::string op;
            reply >> op;
            if (op == "gather") {
                auto local = read_values<int>(reply);
                std::vector<int> result;
                {
                    Callback frame(in_collective_);
                    try { result = allgather(std::move(local)); }
                    catch (...) { host.abort_schedule(); throw; }
                }
                host.send(values(result));
            } else if (op == "reduce") {
                std::string name;
                if (!(reply >> name) || (name != "MAX" && name != "SUM"))
                    throw std::runtime_error("MTP Dao: invalid reduction");
                auto result = read_values<double>(reply);
                {
                    Callback frame(in_collective_);
                    try { allreduce(result, name == "MAX" ? c10d::ReduceOp::MAX : c10d::ReduceOp::SUM); }
                    catch (...) { host.abort_schedule(); throw; }
                }
                host.send(values(result));
            } else {
                if (op == "lengths") {
                    seqlens_q = read_values<int>(reply);
                    return;
                }
                if (op == "assert") {
                    std::string id;
                    reply >> id;
                    if (id == "count_pair") {
                        for (const auto &s : scheduled) {
                            const auto &mtp = s->mtp;
                            TORCH_CHECK(mtp.process_cnt <= mtp.schedule_cnt && mtp.schedule_cnt <= mtp.process_cnt + 1,
                                        "schedule_cnt: ", mtp.schedule_cnt, ", process_cnt: ", mtp.process_cnt, "，不应该。");
                        }
                    } else if (id == "rates_size") {
                        for (const auto &s : scheduled) {
                            int nd = static_cast<int>(s->mtp.draft_tokens.size());
                            for (const auto *row : {&s->mtp.accept_rates, &s->mtp.prev_accept_rates}) {
                                const auto &rates = *row;
                                if (!rates.empty()) { TORCH_CHECK(static_cast<int>(rates.size()) == nd); }
                            }
                        }
                    } else if (id == "best_bsz") {
                        // The broker reports this assertion by name. No batch size is published on failure.
                        const int best_bsz = -1, num_seqs = static_cast<int>(scheduled.size());
                        TORCH_CHECK(best_bsz >= num_seqs);
                    }
                }
                throw std::runtime_error("MTP Dao: unexpected scheduler result: " + op);
            }
        }
    }

private:
    struct Callback {
        bool &active;
        bool previous;
        explicit Callback(bool &flag) : active(flag), previous(flag) { active = true; }
        ~Callback() { active = previous; }
    };
    void reject_reentry() const {
        if (in_collective_)
            throw std::logic_error("MTP Dao: cannot move or replace a scheduler object inside its own collective");
    }
    deepinfer::mtp_dao::Channel &connection() const {
        if (!channel_) channel_ = std::make_unique<deepinfer::mtp_dao::Channel>();
        return *channel_;
    }
    mutable std::recursive_mutex mutex_;
    mutable bool in_collective_ = false;
    mutable std::unique_ptr<deepinfer::mtp_dao::Channel> channel_;
    std::vector<std::pair<int, float>> curve_;
};
