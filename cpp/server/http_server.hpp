#pragma once
#include "scheduler/scheduler.hpp"
#include "server/tokenizer.hpp"
#include <atomic>
#include <cstdint>
#include <string>

namespace amperegen {

using SocketFd = intptr_t;
inline constexpr SocketFd kInvalidSocket = -1;

class HttpServer {
public:
    HttpServer(Scheduler& sched, const NativeTokenizer& tok, const std::string& host, int port);
    ~HttpServer();

    void serve(); // blocking accept loop until stop()
    void stop();

private:
    Scheduler& sched_;
    const NativeTokenizer& tok_;
    std::string host_;
    int port_;
    SocketFd listen_fd_ = kInvalidSocket;
    std::atomic<bool> stop_flag_{false};

    void handle_client(SocketFd client_fd);
    void handle_health(SocketFd fd);
    void handle_models(SocketFd fd);
    void handle_metrics(SocketFd fd);
    void handle_server_info(SocketFd fd);
    void handle_webchat(SocketFd fd);
    void handle_dashboard(SocketFd fd);
    void handle_usage(SocketFd fd);
    void handle_favicon(SocketFd fd);
    void handle_completions(SocketFd fd, const std::string& body, bool is_chat);
};

} // namespace amperegen
