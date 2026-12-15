#pragma once

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char **environ;
#endif

namespace deepinfer::sequence_dao {

namespace detail {

inline void check(int error, const char *operation) {
    if (error) throw std::system_error(error, std::generic_category(), operation);
}

class Descriptor {
public:
    explicit Descriptor(int fd) : value(fd) {}
    Descriptor(const Descriptor &) = delete;
    ~Descriptor() { if (value >= 0) ::close(value); }
    // Do not let closing the socket in the child undo a stdin/stdout redirection.
    void isolate() {
        if (value <= STDERR_FILENO) {
            int spare = ::fcntl(value, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
            if (spare < 0) check(errno, "Sequence Dao: duplicate socket");
            ::close(value);
            value = spare;
        } else if (::fcntl(value, F_SETFD, FD_CLOEXEC) < 0) {
            check(errno, "Sequence Dao: close-on-exec");
        }
    }
    // Set the parent endpoint itself nonblocking. A large write must not
    // sleep inside send() when the peer stops draining its socket.
    void nonblocking() const {
        int flags = ::fcntl(value, F_GETFL);
        if (flags < 0 || ::fcntl(value, F_SETFL, flags | O_NONBLOCK) < 0)
            check(errno, "Dao furnace: nonblocking socket");
    }
    int value;
};

#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
struct SpawnAttributes {
    posix_spawnattr_t value;
    SpawnAttributes() { check(::posix_spawnattr_init(&value), "Sequence Dao: spawn attributes"); }
    SpawnAttributes(const SpawnAttributes &) = delete;
    ~SpawnAttributes() { ::posix_spawnattr_destroy(&value); }
};
#endif

struct SpawnActions {
    posix_spawn_file_actions_t actions;
    SpawnActions() { check(::posix_spawn_file_actions_init(&actions), "Sequence Dao: file actions"); }
    SpawnActions(const SpawnActions &) = delete;
    ~SpawnActions() { ::posix_spawn_file_actions_destroy(&actions); }
};

inline std::vector<int64_t> integers(std::string_view line) {
    auto next = line.data();
    const auto end = next + line.size();
    auto spaces = [&] { while (next != end && (*next == ' ' || *next == '\t' || *next == '\r')) ++next; };
    auto match = [&](char expected) {
        spaces();
        if (next == end || *next != expected) return false;
        ++next;
        return true;
    };
    std::vector<int64_t> result;
    if (!match('[')) throw std::runtime_error("Sequence Dao: expected an integer array");
    if (!match(']')) {
        do {
            spaces();
            int64_t value;
            const auto parsed = std::from_chars(next, end, value);
            if (parsed.ec != std::errc{}) throw std::runtime_error("Sequence Dao: invalid integer in reply");
            next = parsed.ptr;
            result.push_back(value);
        } while (match(','));
        if (!match(']')) throw std::runtime_error("Sequence Dao: invalid reply delimiter");
    }
    spaces();
    if (next != end) throw std::runtime_error("Sequence Dao: trailing reply data");
    return result;
}

template <typename Arguments>
std::string request(std::string_view operation, const Arguments &args) {
    if (operation.empty() || operation.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.") != std::string_view::npos) {
        throw std::invalid_argument("Sequence Dao: invalid operation name");
    }
    std::string frame = "[\"";
    frame.append(operation);
    frame += '"';
    for (int64_t value : args) {
        char buffer[24];
        auto last = std::to_chars(buffer, buffer + sizeof(buffer), value);
        frame += ',';
        frame.append(buffer, last.ptr);
    }
    frame += "]\n";
    return frame;
}

inline int frame_timeout_ms(const char *variable) {
    const char *setting = std::getenv(variable);
    if (!setting || !*setting) return 120000;
    std::string_view text(setting);
    int value;
    auto parsed = std::from_chars(text.begin(), text.end(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.end() || value < 1)
        throw std::invalid_argument(std::string(variable) + ": expected a positive timeout in milliseconds");
    return value;
}

// One budget covers the entire outgoing frame and its reply. Partial progress
// and interrupted system calls never reset it. Host callbacks run between frames.
inline std::vector<int64_t> exchange_frame(int fd, const std::string &frame, int timeout_ms, const char *role) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + milliseconds(timeout_ms);
    auto wait_ready = [&](short events, const char *phase) {
        pollfd socket{fd, events, 0};
        for (;;) {
            auto ms = ceil<milliseconds>(deadline - steady_clock::now()).count();
            int ready = ms > 0 ? ::poll(&socket, 1, static_cast<int>(ms)) : 0;
            if (ready > 0 && steady_clock::now() < deadline) return;
            if (ready < 0 && errno == EINTR) continue;
            int error = ready < 0 ? errno : ETIMEDOUT;
            throw std::system_error(error, std::generic_category(), std::string(role) + phase);
        }
    };
#ifdef MSG_NOSIGNAL
    constexpr int flags = MSG_NOSIGNAL;
#else
    constexpr int flags = 0;
#endif
    size_t sent = 0;
    while (sent < frame.size()) {
        wait_ready(POLLOUT, ": send");
        auto n = ::send(fd, frame.data() + sent, frame.size() - sent, flags);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n <= 0) {
            int error = n < 0 ? errno : EPIPE;
            throw std::system_error(error, std::generic_category(), std::string(role) + ": send");
        }
        sent += static_cast<size_t>(n);
    }
    std::string reply;
    char buffer[8192];
    for (;;) {
        wait_ready(POLLIN, ": receive");
        auto n = ::recv(fd, buffer, sizeof(buffer), 0);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n < 0) {
            int error = errno;
            throw std::system_error(error, std::generic_category(), std::string(role) + ": receive");
        }
        if (!n) throw std::runtime_error(std::string(role) + ": furnace closed before replying");
        const char *end = buffer + n;
        const char *newline = std::find(static_cast<const char *>(buffer), end, '\n');
        reply.append(buffer, static_cast<size_t>(newline - buffer));
        if (newline != end) {
            if (newline + 1 != end) throw std::runtime_error(std::string(role) + ": extra reply after frame");
            return integers(reply);
        }
    }
}

// A Session owns one subprocess and stream. Sequence calls reuse a thread-local
// session; block allocators bind one session to the lifetime of each native pool.
class Session {
public:
    explicit Session(const char *driver_env = "DEEPINFER_DAO_SEQUENCE_DRIVER",
                     const char *driver_name = "_sequence_driver.dao", int timeout_ms = 0)
        : driver_env_(driver_env), driver_name_(driver_name), timeout_ms_(timeout_ms) {}

    Session(const Session &) = delete;
    ~Session() { close(); }

    bool connected() const noexcept { return fd_ >= 0 && owner_ == ::getpid(); }

    std::vector<int64_t> exchange(const std::string &frame) {
        if (owner_ != ::getpid()) close();
        try {
            const int timeout = timeout_ms_ ? timeout_ms_ : frame_timeout_ms("DEEPINFER_DAO_SEQUENCE_TIMEOUT_MS");
            if (fd_ < 0) start();
            return exchange_frame(fd_, frame, timeout, "Sequence Dao");
        } catch (const std::system_error &error) {
            close(error.code().value() == ETIMEDOUT);
            throw;
        } catch (...) {
            close();
            throw;
        }
    }

    void close(bool timed_out = false) noexcept {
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
                if (timed_out || ++attempt == 25) {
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
        if (!exe || !*exe) throw std::runtime_error("Sequence Dao: set DEEPINFER_DAO_FURNACE to the furnace executable");
        const char *override_driver = std::getenv(driver_env_);
        auto driver = std::filesystem::absolute(override_driver && *override_driver ?
            std::filesystem::path(override_driver) : std::filesystem::path(__FILE__).parent_path() / driver_name_);
        if (!std::filesystem::is_regular_file(driver)) throw std::runtime_error("Sequence Dao: missing driver " + driver.string());
        // Resolve both input paths before changing the child's working directory.
        std::string executable = std::filesystem::absolute(exe).string();
        std::string program = driver.string();
        owner_ = ::getpid();
        char directory[] = "/tmp/deepinfer-sequence-XXXXXX";
        if (!::mkdtemp(directory)) check(errno, "Sequence Dao: temporary directory");
        working_dir_ = directory;
        int sockets[2];
        int type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
        type |= SOCK_CLOEXEC;
#endif
        if (::socketpair(AF_UNIX, type, 0, sockets) < 0) check(errno, "Sequence Dao: socketpair");
        Descriptor parent(sockets[0]), peer(sockets[1]);
        parent.isolate();
        parent.nonblocking();
        peer.isolate();
#ifdef SO_NOSIGPIPE
        int one = 1;
        if (::setsockopt(parent.value, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) < 0) check(errno, "Sequence Dao: suppress SIGPIPE");
#endif
        SpawnActions child;
        auto &actions = child.actions;
#if defined(__APPLE__) && __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 260000
        check(::posix_spawn_file_actions_addchdir(&actions, directory), "Sequence Dao: child directory");
#else
        check(::posix_spawn_file_actions_addchdir_np(&actions, directory), "Sequence Dao: child directory");
#endif
        check(::posix_spawn_file_actions_adddup2(&actions, peer.value, STDIN_FILENO), "Sequence Dao: redirect stdin");
        check(::posix_spawn_file_actions_adddup2(&actions, peer.value, STDOUT_FILENO), "Sequence Dao: redirect stdout");
        check(::posix_spawn_file_actions_addclose(&actions, peer.value), "Sequence Dao: close peer");
        check(::posix_spawn_file_actions_addclose(&actions, parent.value), "Sequence Dao: close parent");
        const posix_spawnattr_t *attributes = nullptr;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
        SpawnAttributes settings;
        check(::posix_spawnattr_setflags(&settings.value, POSIX_SPAWN_CLOEXEC_DEFAULT), "Sequence Dao: isolate descriptors");
        attributes = &settings.value;
        if (::fcntl(STDERR_FILENO, F_GETFD) >= 0)
            check(::posix_spawn_file_actions_addinherit_np(&actions, STDERR_FILENO), "Sequence Dao: keep stderr");
#elif defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 34)
        check(::posix_spawn_file_actions_addclosefrom_np(&actions, STDERR_FILENO + 1), "Sequence Dao: isolate descriptors");
#endif
#endif
        char *args[] = {executable.data(), program.data(), nullptr};
#ifdef __APPLE__
        char **env = *_NSGetEnviron();
#else
        char **env = ::environ;
#endif
        pid_t pid;
        check(::posix_spawn(&pid, executable.c_str(), &actions, attributes, args, env), "Sequence Dao: start furnace");
        child_ = pid;
        fd_ = parent.value;
        parent.value = -1;
    }
    const char *driver_env_;
    const char *driver_name_;
    const int timeout_ms_;
    int fd_ = -1;
    pid_t owner_ = 0;
    pid_t child_ = -1;
    std::string working_dir_;
};

inline Session &session() {
    thread_local Session current;
    return current;
}

} // namespace detail

inline std::vector<int64_t> call(std::string_view op, std::initializer_list<int64_t> args = {}) {
    return detail::session().exchange(detail::request(op, args));
}

inline std::vector<int64_t> call(std::string_view op, const std::vector<int64_t> &args) {
    return detail::session().exchange(detail::request(op, args));
}

inline int64_t scalar(std::string_view op, std::initializer_list<int64_t> args = {}) {
    auto result = call(op, args);
    if (result.size() != 1) throw std::runtime_error("Sequence Dao: expected exactly one result");
    return result.front();
}

inline void close_session() noexcept { detail::session().close(); }

} // namespace deepinfer::sequence_dao
