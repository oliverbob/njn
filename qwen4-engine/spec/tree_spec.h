// tree_spec.h - verification tree: layout, attention mask, accept walk, state-slot plan.
//
// One verify pass evaluates the root (last committed token) plus all draft nodes in a
// single batch. Row i of the batch is tree node i. What the GPU side needs per row:
//   * position id            = base_pos + depth[i]
//   * attention visibility   = anc_mask[i]  (bit j set if node j is node i or an ancestor)
//   * recurrent parent slot  = parent[i]    (GatedDeltaNet / conv state is read from
//     the parent's output slot, written to slot i)
// After the pass, accept() chooses the committed path from the model's own argmax per row.
#pragma once

#include "suffix_draft.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace njn {

inline constexpr int k_max_tree_rows = 32;  // anc_mask is 32 bits: root + up to 31 drafts

struct Tree {
    std::vector<Tok> tok;                    // [rows] tok[0] = root
    std::vector<int> parent;                 // [rows] parent[0] = -1
    std::vector<int> depth;                  // [rows] depth[0] = 0
    std::vector<uint32_t> anc_mask;          // [rows]
    std::vector<std::vector<int>> children;  // [rows]
    int rows() const { return static_cast<int>(tok.size()); }
};

inline Tree make_tree(Tok root, const std::vector<DraftNode>& drafts) {
    if (static_cast<int>(drafts.size()) + 1 > k_max_tree_rows) throw std::runtime_error("tree too large");
    Tree t;
    const int rows = static_cast<int>(drafts.size()) + 1;
    t.tok.resize(rows);
    t.parent.assign(rows, -1);
    t.depth.resize(rows);
    t.depth[0] = 0;
    t.anc_mask.resize(rows);
    t.children.assign(rows, {});
    t.tok[0] = root;
    t.anc_mask[0] = 1u;
    for (int i = 1; i < rows; ++i) {
        const DraftNode& d = drafts[i - 1];
        const int p = d.parent < 0 ? 0 : d.parent + 1;
        if (p >= i) throw std::runtime_error("parent must precede child");
        t.tok[i] = d.tok;
        t.parent[i] = p;
        t.depth[i] = t.depth[p] + 1;
        t.anc_mask[i] = t.anc_mask[p] | (1u << i);
        t.children[p].push_back(i);
    }
    return t;
}

// Tokens on the path root -> node i (inclusive).
inline std::vector<Tok> path_tokens(const Tree& t, int i) {
    std::vector<Tok> p;
    for (int k = i; k >= 0; k = t.parent[k]) p.push_back(t.tok[k]);
    std::reverse(p.begin(), p.end());
    return p;
}

struct Accepted {
    std::vector<int> path;     // node indices, starts with 0 (root)
    std::vector<Tok> commit;   // tokens to append to the sequence (accepted drafts + 1 bonus)
    int accepted_drafts() const { return static_cast<int>(path.size()) - 1; }
};

// pred[i] = the model's greedy next token after consuming the path root -> i.
// Walk from the root: follow the child whose token equals pred[current]; stop at the first
// miss. The model's own prediction at the stopping node is the bonus token, so every round
// commits at least 1 token and the output is identical to plain greedy decoding.
inline Accepted accept(const Tree& t, const std::vector<Tok>& pred) {
    if (pred.size() != t.rows()) throw std::runtime_error("pred size");
    Accepted a;
    int cur = 0;
    a.path.push_back(0);
    for (;;) {
        int nxt = -1;
        for (int c : t.children[cur])
            if (t.tok[c] == pred[cur]) { nxt = c; break; }
        if (nxt < 0) break;
        cur = nxt;
        a.path.push_back(cur);
        a.commit.push_back(t.tok[cur]);
    }
    a.commit.push_back(pred[cur]);
    return a;
}

// What to do with per-row device state after accept():
//   * KV cache: rows were written at slots base_pos + row. Keep only the rows in `path`;
//     compact them to consecutive positions base_pos + depth (a row already in place needs no copy).
//   * Recurrent (GatedDeltaNet state, conv state): the committed state is the output slot of
//     path.back(); the other slots are discarded (swap a pointer, or copy once per layer).
struct CommitPlan {
    // (src_row, dst_depth) with src != dst, in the order to apply them. Applying in order is safe:
    // path[d] >= d for every d, so a destination never equals the source of a later move.
    std::vector<std::pair<int, int>> kv_moves;
    int state_slot;                             // row whose recurrent output becomes the new state
};

inline CommitPlan plan_commit(const Accepted& a) {
    CommitPlan c;
    for (size_t d = 1; d < a.path.size(); ++d)
        if (a.path[d] != static_cast<int>(d)) c.kv_moves.push_back({a.path[d], static_cast<int>(d)});
    c.state_slot = a.path.back();
    return c;
}

}  // namespace njn