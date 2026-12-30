// spec_sim.cpp - correctness tests + a toy simulation for suffix drafting with tree verify.
//
// The "model" is a pure function of the context, so we can check the one property that
// matters: speculative decoding output == plain greedy output, token for token. The speed
// numbers printed at the end come from a COST MODEL, not from a GPU.
#include "tree_spec.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace njn;

static int g_fail = 0;
#define CHECK(c)                                                         \
    do {                                                                   \
        if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x *= 0xc4ceb9fe1a85ec53ull;
    return x;
}

struct ToyModel {
    int vocab;      // size of the "novel token" alphabet
    int noise_pct;  // % of positions where the model says something unpredictable
    int period = 200;
    // Pure function of the context (only its length matters): the "document" is a fixed
    // passage of `period` tokens that the model keeps re-emitting, like boilerplate or quoted
    // code, except at "surprise" positions where it emits a fresh token. Surprises are what a
    // drafter cannot guess; after one, the suffix match recovers once min-order (3) tokens of
    // the passage have been seen.
    Tok next(const std::vector<Tok>& ctx) const {
        const size_t n = ctx.size();
        const uint64_t hn = mix64(n * 0x9e3779b97f4a7c15ull);
        if (hn % 100 < static_cast<uint64_t>(noise_pct)) return static_cast<Tok>(100000 + (hn / 100) % vocab);
        return static_cast<Tok>(mix64((n % period) + 77) % 4096);
    }
};

struct Stats {
    int rounds = 0;
    long tokens = 0;
    long rows = 0;
    bool identical = false;
};

static Stats run(const ToyModel& m, int n_prompt, int n_gen, int max_nodes, bool adaptive, bool use_spec) {
    std::vector<Tok> seq;
    while (static_cast<int>(seq.size()) < n_prompt) seq.push_back(m.next(seq));

    // reference: plain greedy
    std::vector<Tok> ref = seq;
    for (int i = 0; i < n_gen; ++i) ref.push_back(m.next(ref));

    std::vector<Tok> out = seq;
    SuffixIndex idx;
    idx.append_many(out.data(), out.size());
    DraftLength dl(2, 8, 4);
    Stats st;
    while (static_cast<int>(out.size()) < n_prompt + n_gen) {
        std::vector<DraftNode> drafts;
        if (use_spec) drafts = idx.propose(max_nodes, adaptive ? dl.depth() : 8);
        Tree t = make_tree(out.back(), drafts);
        std::vector<Tok> pred(t.rows());
        for (int i = 0; i < t.rows(); ++i) {  // "verify pass": model argmax at every row
            std::vector<Tok> ctx(out.begin(), out.end() - 1);  // everything before the root
            for (Tok x : path_tokens(t, i)) ctx.push_back(x);
            pred[i] = m.next(ctx);
        }
        Accepted a = accept(t, pred);
        int max_depth = 0;
        for (int d : t.depth) max_depth = std::max(max_depth, d);
        dl.on_round(max_depth, a.accepted_drafts());
        for (Tok x : a.commit) {
            out.push_back(x);
            idx.append(x);
        }
        ++st.rounds;
        st.tokens += static_cast<long>(a.commit.size());
        st.rows += t.rows();
    }
    out.resize(n_prompt + n_gen);
    st.identical = (out == std::vector<Tok>(ref.begin(), ref.begin() + n_prompt + n_gen));
    return st;
}

static void test_tree_basics() {
    // root=7; drafts: 0:(10, root) 1:(11, node0) 2:(12, node0) 3:(20, root)
    std::vector<DraftNode> d = {{10, -1}, {11, 0}, {12, 0}, {20, -1}};
    Tree t = make_tree(7, d);
    CHECK(t.rows() == 5);
    CHECK(t.depth[2] == 2 && t.depth[4] == 1);
    CHECK(t.anc_mask[0] == 0b00001u);
    CHECK(t.anc_mask[1] == 0b00011u);
    CHECK(t.anc_mask[2] == 0b00111u);
    CHECK(t.anc_mask[3] == 0b01011u);  // sibling 12 (row 3) is NOT visible from row 2
    CHECK(t.anc_mask[4] == 0b10001u);
    CHECK((path_tokens(t, 3) == std::vector<Tok>{7, 10, 12}));

    // model agrees with root->10->12, then predicts 99
    std::vector<Tok> pred(5, 0);
    pred[0] = 10; pred[1] = 12; pred[3] = 99; pred[2] = 5; pred[4] = 5;
    Accepted a = accept(t, pred);
    CHECK((a.path == std::vector<int>{0, 1, 3}));
    CHECK((a.commit == std::vector<Tok>{10, 12, 99}));
    CommitPlan cp = plan_commit(a);
    CHECK(cp.state_slot == 3);
    CHECK((cp.kv_moves == std::vector<std::pair<int, int>>{{3, 2}}));

    // no draft accepted: still commits exactly one token (the model's own)
    std::vector<Tok> pred2(5, 55);
    Accepted b = accept(t, pred2);
    CHECK(b.commit.size() == 1 && b.commit[0] == 55 && b.path.size() == 1);
    // empty draft
    Tree e = make_tree(3, {});
    Accepted c = accept(e, {8});
    CHECK(c.commit.size() == 1 && c.commit[0] == 8);
}

static void test_suffix_index() {
    SuffixIndex idx;
    std::vector<Tok> text = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    // "5 6 7 8 9 10 11" has appeared before and was followed by 12 13 14
    idx.append_many(text.data(), text.size() - 0);
    auto p = idx.propose(8, 4);
    CHECK(!p.empty());
    CHECK(p[0].tok == 12 && p[0].parent == -1);
    CHECK(p.size() >= 3 && p[1].tok == 13 && p[1].parent == 0 && p[2].tok == 14 && p[2].parent == 1);
    CHECK(idx.last_match_order() >= 5);

    // fresh text has no match
    SuffixIndex fresh;
    for (Tok i = 100; i < 140; ++i) fresh.append(i);
    CHECK(fresh.propose(8, 4).empty());

    // branching: same 3-gram followed by two different tokens
    SuffixIndex br;
    std::vector<Tok> bt = {1, 2, 3, 40, 7, 8, 1, 2, 3, 50, 9, 1, 2, 3};
    br.append_many(bt.data(), bt.size());
    auto q = br.propose(8, 2);
    bool has40 = false, has50 = false;
    for (auto& n : q) {
        if (n.parent == -1 && n.tok == 40) has40 = true;
        if (n.parent == -1 && n.tok == 50) has50 = true;
    }
    CHECK(has40 && has50);
    for (size_t i = 0; i < q.size(); ++i) CHECK(q[i].parent < static_cast<int>(i));  // topological

    // max_nodes honoured
    CHECK(br.propose(1, 4).size() == 1);

    // trimming keeps working
    SuffixIndex small(64);
    for (int i = 0; i < 1000; ++i) small.append(i % 17);
    CHECK(small.size() <= 64);
    CHECK(!small.propose(4, 4).empty());
}

int main() {
    test_tree_basics();
    test_suffix_index();

    struct Cfg { const char* name; int vocab; int noise; };
    const Cfg cfgs[] = {{"predictable (2% surprises)", 5000, 2},
                        {"mixed (8% surprises)", 5000, 8},
                        {"hard (25% surprises)", 5000, 25},
                        {"mostly novel (60%)", 5000, 60}};
    std::printf("\n%-30s %8s %10s %10s | modeled speedup (cost = 1 + a*(rows-1))\n", "workload", "rounds", "tok/round", "rows/round");
    std::printf("%-30s %8s %8s %10s | %7s %7s %7s\n", "", "", "", "", "a=0.05", "a=0.10", "a=0.20");
    for (const Cfg& c : cfgs) {
        ToyModel m{c.vocab, c.noise};
        Stats s = run(m, 300, 4000, 8, true, true);
        CHECK(s.identical);
        Stats plain = run(m, 300, 4000, 8, true, false);
        CHECK(plain.identical);
        const double tpr = double(s.tokens) / s.rounds, rpr = double(s.rows) / s.rounds;
        auto sp = [&](double a) { return tpr / (1.0 + a * (rpr - 1.0)); };
        std::printf("%-30s %8d %8.2f %10.2f | %7.2fx %7.2fx %7.2fx   %s\n", c.name, s.rounds, tpr, rpr, sp(0.05), sp(0.10), sp(0.20),
                    s.identical ? "output==greedy" : "MISMATCH");
    }
    std::printf("\n%s\n", g_fail ? "FAILED" : "all checks passed");
    return g_fail ? 1 : 0;
}