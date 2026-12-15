// Build with -std=c++20 -pthread -I csrc/engine and run in a fresh temporary
// directory with DEEPINFER_DAO_FURNACE pointing to the real executable.
#include "_scheduler_transport.hpp"
#include <fstream>
#include <iostream>
#include <thread>

using namespace std::chrono;
namespace seq = deepinfer::sequence_dao;
namespace sched = deepinfer::scheduler_dao;
namespace fs = std::filesystem;

static void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static int open_fds() {
    int count = 0;
    for (int i = 0; i < 256; ++i) count += ::fcntl(i, F_GETFD) >= 0;
    return count;
}

static void partial_reply() {
    int sockets[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0, "socketpair");
    seq::detail::Descriptor client(sockets[0]), peer(sockets[1]);
    client.nonblocking();
    // A peer that keeps sending fragments without a newline must not renew the budget.
    std::thread trickle([&] {
        for (int i = 0; i < 10; ++i) {
            ::write(peer.value, " ", 1);
            std::this_thread::sleep_for(milliseconds(40));
        }
    });
    auto start = steady_clock::now();
    bool expired = false;
    try { seq::detail::exchange_frame(client.value, "[]\n", 150, "probe"); }
    catch (const std::system_error &e) { expired = e.code().value() == ETIMEDOUT; }
    auto ms = duration_cast<milliseconds>(steady_clock::now() - start).count();
    trickle.join();
    require(expired && ms >= 140 && ms < 350, "partial reply extended deadline");
    std::cout << "partial reply " << ms << " ms" << std::endl;
}

static void test(bool scheduler) {
    const char *var = scheduler ? "DEEPINFER_DAO_SCHEDULER_TIMEOUT_MS" : "DEEPINFER_DAO_SEQUENCE_TIMEOUT_MS";
    auto query = [&] {
        if (scheduler) return sched::run("is_empty", {0}) == sched::Values{1};
        return seq::scalar("SequenceData.get_output_len", {8, 3}) == 5;
    };
    const int baseline = open_fds();
    for (const char *bad : {"0", "-1", "2ms", "2147483648", " 1"}) {
        ::setenv(var, bad, 1);
        try { query(); throw std::runtime_error("accepted invalid timeout"); }
        catch (const std::invalid_argument &) {}
    }
    ::unsetenv(var);
    require(seq::detail::frame_timeout_ms(var) == 120000, "default deadline");
    for (bool writing : {false, true}) {
        require(query(), "warmup");
        pid_t pid = -1;
        std::string dir;
        std::ifstream record(std::getenv("PROBE_RECORD"));
        record >> pid >> dir;
        record.close();
        require(pid > 0 && ::waitpid(pid, nullptr, WNOHANG) == 0 && fs::is_directory(dir), "owned furnace");
        auto pause_child = [&] {
            int status;
            require(::kill(pid, SIGSTOP) == 0 && ::waitpid(pid, &status, WUNTRACED) == pid &&
                    WIFSTOPPED(status), "stop child");
        };
        sched::Values large(1024 * 1024, 1);
        int callbacks = 0;
        if (!scheduler || writing) pause_child();
        ::setenv(var, "150", 1);
        auto start = steady_clock::now();
        try {
            if (writing && scheduler)
                sched::run("is_empty", large, [](int, const auto &) -> sched::Values { return {}; });
            else if (writing)
                seq::call("SequenceData.get_output_len", large);
            else if (!scheduler)
                query();
            else
                sched::run("get_finished_seqs_info", {1}, [&](int event, const auto &) -> sched::Values {
                    require(event == 1, "unexpected callback");
                    ++callbacks;
                    std::this_thread::sleep_for(milliseconds(220));
                    pause_child();
                    start = steady_clock::now();
                    return {1, 3};
                });
            throw std::runtime_error("missing timeout");
        } catch (const std::system_error &error) {
            require(error.code().value() == ETIMEDOUT, "wrong error code");
            require(std::string(error.what()).find(writing ? ": send" : ": receive") != std::string::npos,
                    "wrong timeout direction");
        }
        const auto ms = duration_cast<milliseconds>(steady_clock::now() - start).count();
        require(ms >= 140 && ms < 1500, "timeout outside budget and cleanup tolerance");
        require(callbacks == int(scheduler && !writing), "callback replayed");
        require(::waitpid(pid, nullptr, WNOHANG) == -1 && errno == ECHILD, "child not reaped");
        require(!fs::exists(dir) && open_fds() == baseline, "session not released");
        ::unsetenv(var);
        require(query(), "explicit retry");
        std::cout << var << (writing ? " send " : " receive ") << ms << " ms, callbacks=" << callbacks
                  << ", reaped, retry OK" << std::endl;
    }
    if (scheduler) sched::detail::sessions().stack.clear();
    else seq::close_session();
}

int main(int argc, char **argv) {
    // An exec wrapper records only the current test's direct child.
    if (argc == 2 && std::getenv("PROBE_RECORD") && std::getenv("PROBE_FURNACE")) {
        std::ofstream(std::getenv("PROBE_RECORD")) << ::getpid() << ' ' << fs::current_path().string();
        ::execl(std::getenv("PROBE_FURNACE"), std::getenv("PROBE_FURNACE"), argv[1], nullptr);
        return 2;
    }
    const char *furnace = std::getenv("DEEPINFER_DAO_FURNACE");
    require(furnace && fs::is_regular_file(furnace), "set DEEPINFER_DAO_FURNACE");
    ::setenv("PROBE_FURNACE", fs::absolute(furnace).c_str(), 1);
    ::setenv("PROBE_RECORD", fs::absolute("probe-child").c_str(), 1);
    ::setenv("DEEPINFER_DAO_FURNACE", fs::absolute(argv[0]).c_str(), 1);
    partial_reply();
    test(false);
    test(true);
}
