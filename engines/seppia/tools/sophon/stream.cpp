#include "sophon/stream.h"

namespace sophon::stream {

std::atomic<bool> cancel{false};
std::atomic<long> pid{0};
std::atomic<bool> running{false};
std::mutex mtx;
std::deque<StreamEv> queue;

void push(const std::string& ev, const json& obj) {
    std::lock_guard<std::mutex> lk(mtx);
    queue.push_back(StreamEv{ev, obj});
}

}  // namespace sophon::stream