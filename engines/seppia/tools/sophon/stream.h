#pragma once
// Streaming coordination state shared between the stream worker thread and the
// UI thread: the cancel flag, the live curl PID (so Esc can kill it), and the
// normalized-event queue the UI drains each tick.

#include <atomic>
#include <deque>
#include <mutex>
#include <string>

#include <nlohmann/json.hpp>

namespace sophon::stream {

using json = nlohmann::json;

struct StreamEv {
    std::string ev;
    json obj;
};

extern std::atomic<bool> cancel;
extern std::atomic<long> pid;
extern std::atomic<bool> running;
extern std::mutex mtx;
extern std::deque<StreamEv> queue;

void push(const std::string& ev, const json& obj);

}  // namespace sophon::stream