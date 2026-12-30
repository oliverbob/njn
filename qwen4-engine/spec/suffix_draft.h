// suffix_draft.h - CPU-only n-gram / suffix drafter for speculative decoding.
//
// Original implementation of the public idea "propose the continuation that followed
// the longest earlier occurrence of the current suffix" (cf. SuffixDecoding, arXiv 2411.04975).
//
// The drafter keeps the whole token history (prompt + generated text) and, for a few
// n-gram orders, remembers where each n-gram occurred. propose() looks up the longest
// order that matches the current tail of the history, collects the continuations that
// followed earlier occurrences, merges them into a small trie, and returns the best
// `max_nodes` nodes (best-first by support) as a draft tree.
//
// Nothing here touches the GPU or the model.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <vector>

namespace njn {

using Tok = int32_t;

// One drafted token. parent == -1 means "child of the root", where the root is the last
// committed token (its logits are what the verifier computes first). Parents always
// appear before their children in the returned array.
struct DraftNode {
    Tok tok;
    int parent;
};

class SuffixIndex {
  public:
    // n-gram orders, longest first. Longer match => more reliable continuation.
    static constexpr int k_orders[] = {12, 8, 5, 3};
    static constexpr int k_num_orders = 4;
    static constexpr int k_slots = 8;  // remembered occurrences per n-gram (newest kept)

    explicit SuffixIndex(size_t max_hist = size_t{1} << 20) : max_hist_(max_hist) {}

    size_t size() const { return hist_.size(); }
    const std::vector<Tok>& history() const { return hist_; }

    void append(Tok t) {
        hist_.push_back(t);
        index_tail();
        if (hist_.size() > max_hist_) trim();
    }

    void append_many(const Tok* t, size_t n) {
        for (size_t i = 0; i < n; ++i) append(t[i]);
    }

    void clear() {
        hist_.clear();
        map_.clear();
    }

    // Length of the n-gram order that produced the last non-empty proposal (0 = none).
    int last_match_order() const { return last_order_; }

    // Build a draft tree for the current tail of the history.
    //   max_nodes: cap on returned nodes (excluding the root)
    //   max_depth: cap on tokens drafted along any one path
    std::vector<DraftNode> propose(int max_nodes, int max_depth) {
        last_order_ = 0;
        const size_t n = hist_.size();
        if (max_nodes <= 0 || max_depth <= 0) return {};
        for (int oi = 0; oi < k_num_orders; ++oi) {
            const int o = k_orders[oi];
            if (n < static_cast<size_t>(o)) continue;
            auto it = map_.find(key(n - o, o));
            if (it == map_.end()) continue;
            std::vector<uint32_t> cand;
            const Slot& s = it->second;
            for (int i = 0; i < s.count; ++i) {  // newest first
                const uint32_t p = s.pos[(s.head + k_slots - 1 - i) % k_slots];
                if (p >= n) continue;  // continuation does not exist yet (the tail itself)
                // hash collisions are possible: confirm the tokens really match
                if (!std::equal(hist_.begin() + (p - o), hist_.begin() + p, hist_.begin() + (n - o))) continue;
                cand.push_back(p);
            }
            if (cand.empty()) continue;
            last_order_ = o;
            return build(cand, max_nodes, max_depth);
        }
        return {};
    }

  private:
    struct Slot {
        uint32_t pos[k_slots] = {};
        uint8_t head = 0;   // next write index
        uint8_t count = 0;  // valid entries
    };

    static uint64_t mix(uint64_t h, uint64_t x) {
        h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 32;
        return h;
    }

    uint64_t key(size_t start, int order) const {
        uint64_t h = 0x243f6a8885a308d3ull ^ static_cast<uint64_t>(order);
        for (int i = 0; i < order; ++i) h = mix(h, static_cast<uint32_t>(hist_[start + i]));
        return h;
    }

    // Index the n-grams that end at the newest token. The stored position is the index of
    // the token that FOLLOWS the n-gram (== hist_.size() right now, valid once more text arrives).
    void index_tail() {
        const size_t n = hist_.size();
        for (int oi = 0; oi < k_num_orders; ++oi) {
            const int o = k_orders[oi];
            if (n < static_cast<size_t>(o)) continue;
            Slot& s = map_[key(n - o, o)];
            s.pos[s.head] = static_cast<uint32_t>(n);
            s.head = static_cast<uint8_t>((s.head + 1) % k_slots);
            if (s.count < k_slots) ++s.count;
        }
    }

    // Drop the oldest half of the history and rebuild the index.
    void trim() {
        const size_t drop = hist_.size() / 2;
        hist_.erase(hist_.begin(), hist_.begin() + drop);
        map_.clear();
        std::vector<Tok> keep;
        keep.swap(hist_);
        for (Tok t : keep) {
            hist_.push_back(t);
            index_tail();
        }
    }

    struct TNode {
        Tok tok;
        int parent;
        int support;
        int depth;
        std::vector<int> kids;
    };

    std::vector<DraftNode> build(const std::vector<uint32_t>& cand, int max_nodes, int max_depth) const {
        const size_t n = hist_.size();
        std::vector<TNode> t;
        t.push_back({0, -1, 0, 0, {}});
        for (uint32_t p : cand) {
            int cur = 0;
            for (int d = 0; d < max_depth; ++d) {
                if (p + d >= n) break;
                const Tok x = hist_[p + d];
                int next = -1;
                for (int k : t[cur].kids)
                    if (t[k].tok == x) { next = k; break; }
                if (next < 0) {
                    next = static_cast<int>(t.size());
                    t.push_back({x, cur, 0, t[cur].depth + 1, {}});
                    t[cur].kids.push_back(next);
                }
                ++t[next].support;
                cur = next;
            }
        }
        // best-first selection: higher support first, then shallower, then older insertion
        auto worse = [&](int a, int b) {
            if (t[a].support != t[b].support) return t[a].support < t[b].support;
            if (t[a].depth != t[b].depth) return t[a].depth > t[b].depth;
            return a > b;
        };
        std::priority_queue<int, std::vector<int>, decltype(worse)> pq(worse);
        for (int k : t[0].kids) pq.push(k);
        std::vector<DraftNode> out;
        std::vector<int> out_idx(t.size(), -1);
        while (!pq.empty() && static_cast<int>(out.size()) < max_nodes) {
            const int i = pq.top();
            pq.pop();
            out_idx[i] = static_cast<int>(out.size());
            out.push_back({t[i].tok, t[i].parent == 0 ? -1 : out_idx[t[i].parent]});
            for (int k : t[i].kids) pq.push(k);
        }
        return out;
    }

    size_t max_hist_;
    std::vector<Tok> hist_;
    std::unordered_map<uint64_t, Slot> map_;
    int last_order_ = 0;
};

// Additive-increase / multiplicative-decrease controller for how deep to draft.
// Long drafts only pay off while they keep being accepted; each rejected draft token
// still costs verify work (extra rows, extra experts read).
class DraftLength {
  public:
    DraftLength(int min_depth = 2, int max_depth = 8, int init = 4)
        : min_(min_depth), max_(max_depth), depth_(init) {}
    int depth() const { return depth_; }
    // proposed_depth: deepest path in the draft tree; accepted: draft tokens accepted this round
    void on_round(int proposed_depth, int accepted) {
        if (proposed_depth <= 0) return;
        if (accepted >= proposed_depth) depth_ = std::min(max_, depth_ + 2);
        else depth_ = std::max(min_, (depth_ + accepted) / 2 + 1);
    }

  private:
    int min_, max_, depth_;
};

}  // namespace njn