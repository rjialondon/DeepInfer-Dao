#pragma once

#include "_sequence_transport.hpp"
#include <deque>
#include <utility>

// The scheduler and sequence may both be active on one native stack. They use
// different drivers. Socket framing and descriptor handling use the same ABI.
namespace deepinfer::scheduler_dao {
using Values = std::vector<int64_t>;
namespace detail {
using namespace deepinfer::sequence_dao::detail;
class Session {
public:
    Session() = default;
    Session(const Session &) = delete;
    ~Session() { close(); }

    std::vector<int64_t> exchange(const std::string &frame) {
        if (owner_ != ::getpid()) close();
        try {
            if (fd_ < 0) start();
            size_t sent = 0;
            while (sent < frame.size()) {
#ifdef MSG_NOSIGNAL
                constexpr int flags = MSG_NOSIGNAL;
#else
                constexpr int flags = 0;
#endif
                auto n = ::send(fd_, frame.data() + sent, frame.size() - sent, flags);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) check(n < 0 ? errno : EPIPE, "Scheduler Dao: send");
                sent += static_cast<size_t>(n);
            }
            std::string reply;
            char buffer[8192];
            for (;;) {
                auto n = ::recv(fd_, buffer, sizeof(buffer), 0);
                if (n < 0 && errno == EINTR) continue;
                if (n < 0) check(errno, "Scheduler Dao: receive");
                if (!n) throw std::runtime_error("Scheduler Dao: furnace closed before replying");
                const char *end = buffer + n;
                const char *newline = std::find(static_cast<const char *>(buffer), end, '\n');
                reply.append(buffer, static_cast<size_t>(newline - buffer));
                if (newline != end) {
                    if (newline + 1 != end) throw std::runtime_error("Scheduler Dao: extra reply after frame");
                    return integers(reply);
                }
            }
        } catch (...) {
            abort();
            throw;
        }
    }

    void abort() noexcept {
        // Forked callers inherit a descriptor but do not own its running child.
        if (owner_ == ::getpid() && child_ > 0) {
            pid_t result;
            do { result = ::waitpid(child_, nullptr, WNOHANG); } while (result < 0 && errno == EINTR);
            if (result == 0) ::kill(child_, SIGKILL);
            else child_ = -1;
        }
        close();
    }

    void close() noexcept {
        const bool mine = owner_ == ::getpid();
        if (fd_ >= 0) {
            // fork duplicates the descriptor. Only the owning process may shut
            // down its endpoint; the new process opens its own on first call.
            if (mine) ::shutdown(fd_, SHUT_WR);
            ::close(fd_);
        }
        fd_ = -1;
        if (mine && child_ > 0) {
            for (int attempt = 0;;) {
                auto result = ::waitpid(child_, nullptr, WNOHANG);
                if (result == child_ || (result < 0 && errno != EINTR)) break;
                if (result < 0) continue;
                if (++attempt == 25) {
                    ::kill(child_, SIGKILL);
                    while (::waitpid(child_, nullptr, 0) < 0 && errno == EINTR) {}
                    break;
                }
                ::poll(nullptr, 0, 2);
            }
        }
        if (mine && !working_dir_.empty()) ::rmdir(working_dir_.c_str());
        working_dir_.clear();
        child_ = -1;
        owner_ = 0;
    }

private:
    void start() {
        const char *exe = std::getenv("DEEPINFER_DAO_FURNACE");
        if (!exe || !*exe) throw std::runtime_error("Scheduler Dao: set DEEPINFER_DAO_FURNACE to the furnace executable");
        const char *override_driver = std::getenv("DEEPINFER_DAO_SCHEDULER_DRIVER");
        auto driver = std::filesystem::absolute(override_driver && *override_driver ?
            std::filesystem::path(override_driver) : std::filesystem::path(__FILE__).parent_path() / "_scheduler_driver.dao");
        if (!std::filesystem::is_regular_file(driver)) throw std::runtime_error("Scheduler Dao: missing driver " + driver.string());
        // Resolve both input paths before changing the child's working directory.
        std::string executable = std::filesystem::absolute(exe).string();
        std::string program = driver.string();
        owner_ = ::getpid();
        char directory[] = "/tmp/deepinfer-scheduler-XXXXXX";
        if (!::mkdtemp(directory)) check(errno, "Scheduler Dao: temporary directory");
        working_dir_ = directory;
        int sockets[2];
        int type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
        type |= SOCK_CLOEXEC;
#endif
        if (::socketpair(AF_UNIX, type, 0, sockets) < 0) check(errno, "Scheduler Dao: socketpair");
        Descriptor parent(sockets[0]), peer(sockets[1]);
        parent.isolate();
        peer.isolate();
#ifdef SO_NOSIGPIPE
        int one = 1;
        if (::setsockopt(parent.value, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) < 0) check(errno, "Scheduler Dao: suppress SIGPIPE");
#endif
        SpawnActions child;
        auto &actions = child.actions;
#if defined(__APPLE__) && __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 260000
        check(::posix_spawn_file_actions_addchdir(&actions, directory), "Scheduler Dao: child directory");
#else
        check(::posix_spawn_file_actions_addchdir_np(&actions, directory), "Scheduler Dao: child directory");
#endif
        check(::posix_spawn_file_actions_adddup2(&actions, peer.value, STDIN_FILENO), "Scheduler Dao: redirect stdin");
        check(::posix_spawn_file_actions_adddup2(&actions, peer.value, STDOUT_FILENO), "Scheduler Dao: redirect stdout");
        check(::posix_spawn_file_actions_addclose(&actions, peer.value), "Scheduler Dao: close peer");
        check(::posix_spawn_file_actions_addclose(&actions, parent.value), "Scheduler Dao: close parent");
        const posix_spawnattr_t *attributes = nullptr;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
        SpawnAttributes settings;
        check(::posix_spawnattr_setflags(&settings.value, POSIX_SPAWN_CLOEXEC_DEFAULT), "Scheduler Dao: isolate descriptors");
        attributes = &settings.value;
        if (::fcntl(STDERR_FILENO, F_GETFD) >= 0)
            check(::posix_spawn_file_actions_addinherit_np(&actions, STDERR_FILENO), "Scheduler Dao: keep stderr");
#elif defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 34)
        check(::posix_spawn_file_actions_addclosefrom_np(&actions, STDERR_FILENO + 1), "Scheduler Dao: isolate descriptors");
#endif
#endif
        char *args[] = {executable.data(), program.data(), nullptr};
#ifdef __APPLE__
        char **env = *_NSGetEnviron();
#else
        char **env = ::environ;
#endif
        pid_t pid;
        check(::posix_spawn(&pid, executable.c_str(), &actions, attributes, args, env), "Scheduler Dao: start furnace");
        child_ = pid;
        fd_ = parent.value;
        parent.value = -1;
    }
    int fd_ = -1;
    pid_t owner_ = 0;
    pid_t child_ = -1;
    std::string working_dir_;
};

struct Sessions {
    std::deque<Session> stack;
    size_t depth{};
};

inline Sessions &sessions() {
    thread_local Sessions pool;
    return pool;
}

class Invocation {
public:
    explicit Invocation(Sessions &pool) : pool_(pool), index_(pool.depth) {
        if (index_ == pool.stack.size()) pool.stack.emplace_back();
        ++pool_.depth;
    }
    Invocation(const Invocation &) = delete;
    ~Invocation() { --pool_.depth; }
    Session &session() { return pool_.stack[index_]; }
private:
    Sessions &pool_;
    size_t index_;
};

inline std::string response(const Values &args) {
    std::string line = "[";
    for (auto value : args) {
        if (line.size() > 1) line.push_back(',');
        char buffer[24];
        const auto last = std::to_chars(buffer, buffer + sizeof(buffer), value);
        line.append(buffer, last.ptr);
    }
    line += "]\n";
    return line;
}

template<class Args, class Callback>
Values transact(std::string_view method, const Args &args, Callback &&callback) {
    Invocation active(sessions());
    auto &channel = active.session();
    try {
        auto message = channel.exchange(request(method, args));
        for (;;) {
            if (message.empty()) throw std::runtime_error("Scheduler Dao: empty frame");
            if (message[0] == 0) return Values(message.begin()+1, message.end());
            if (message[0] != 1 || message.size() < 2)
                throw std::runtime_error("Scheduler Dao: invalid event frame");
            Values reply = callback(static_cast<int>(message[1]), Values(message.begin()+2, message.end()));
            message = channel.exchange(response(reply));
        }
    } catch (...) {
        // A host exception abandons this Dao stack. Never send the next method to
        // a furnace still waiting for a callback. Outer calls have their own stack.
        channel.abort();
        throw;
    }
}
} // namespace detail

template<class Callback>
inline Values run(std::string_view method, std::initializer_list<int64_t> args, Callback &&callback) {
    return detail::transact(method, args, std::forward<Callback>(callback));
}
template<class Callback>
inline Values run(std::string_view method, const Values &args, Callback &&callback) {
    return detail::transact(method, args, std::forward<Callback>(callback));
}
inline Values run(std::string_view method, std::initializer_list<int64_t> args = {}) {
    return run(method, args, [](int, const Values &) -> Values {
        throw std::runtime_error("Scheduler Dao: unexpected callback");
    });
}
} // namespace deepinfer::scheduler_dao
