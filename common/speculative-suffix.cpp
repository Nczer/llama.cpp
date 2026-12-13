#include "speculative-suffix.h"

#include "llama.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <string>

namespace {

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

struct Seg {
    int  s;
    int  e;
    bool num;
};

struct ColFit {
    bool      ok     = false;
    int       deg    = 0;
    int       at     = -1;
    long long tab[4] = { 0, 0, 0, 0 };

    long long advance() {
        for (int k = deg - 1; k >= 0; --k) {
            tab[k] += tab[k + 1];
        }
        return tab[0];
    }
};

bool fit_column(const std::vector<long long> & v, ColFit & f) {
    const int t = (int) v.size();
    if (t < 3 || t > 8) {
        return false;
    }
    long long lvl[4][8];
    int len[4];
    for (int i = 0; i < t; ++i) {
        lvl[0][i] = v[i];
    }
    len[0] = t;
    for (int k = 1; k < 4; ++k) {
        len[k] = std::max(0, len[k - 1] - 1);
        for (int i = 0; i < len[k]; ++i) {
            lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
        }
    }
    for (int deg = 0; deg < 4; ++deg) {
        const int need = deg == 0 ? 3 : deg + 2;
        if (t < need || len[deg] < 2) {
            continue;
        }
        bool constant = true;
        for (int i = 1; i < len[deg]; ++i) {
            if (lvl[deg][i] != lvl[deg][0]) {
                constant = false;
                break;
            }
        }
        if (!constant) {
            continue;
        }
        f.ok  = true;
        f.deg = deg;
        for (int k = 0; k <= deg; ++k) {
            f.tab[k] = lvl[k][len[k] - 1];
        }
        return true;
    }
    return false;
}

constexpr int32_t kShadowSentinel        = std::numeric_limits<int32_t>::max();
constexpr size_t  kShadowMaxPromptTokens = 32768;

std::string shadow_json_escape(const std::string & raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 16);
    static const char kHex[] = "0123456789abcdef";
    for (unsigned char c : raw) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n");  break;
            case '\r': out.append("\\r");  break;
            case '\t': out.append("\\t");  break;
            default:
                if (c < 0x20u) {
                    out.append("\\u00");
                    out.push_back(kHex[(c >> 4) & 0xFu]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back((char) c);
                }
                break;
        }
    }
    return out;
}

std::string prefix_lines(const std::string & raw, char prefix) {
    if (raw.empty()) {
        return {};
    }
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 10);
    out.push_back('\n');
    out.push_back(prefix);
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        out.push_back(c);
        if (c == '\n' && i + 1 < raw.size()) {
            out.push_back(prefix);
        }
    }
    return out;
}

// Compact linear-time Suffix Automaton over a shadow token sequence.
class ShadowSam {
public:
    struct Match {
        int    len      = 0;
        size_t cont_pos = 0;
    };

    void clear() {
        tokens_.clear();
        states_.clear();
        edges_.clear();
        edge_mask_ = 0;
    }

    bool empty() const {
        return tokens_.empty() || states_.empty();
    }

    void build(std::vector<int32_t> tokens) {
        clear();
        if (tokens.size() < 2) {
            return;
        }
        tokens_ = std::move(tokens);
        const size_t N = tokens_.size();

        states_.reserve(N * 2 + 1);
        states_.push_back(State{});
        size_t ecap = 16;
        while (ecap < N * 6 + 16) {
            ecap <<= 1;
        }
        edges_.assign(ecap, Edge{});
        edge_mask_ = ecap - 1;

        int32_t last = 0;
        for (size_t p = 0; p < N; ++p) {
            const int32_t tok = tokens_[p];
            const int32_t cur = (int32_t) states_.size();
            State st;
            st.len = states_[(size_t) last].len + 1;
            if (p + 1 < N && tokens_[p + 1] != kShadowSentinel) {
                st.last_valid_pos = (uint32_t) p;
                st.has_valid      = true;
            }
            states_.push_back(st);

            int32_t v = last;
            while (v >= 0 && find_edge(v, tok) < 0) {
                set_edge(v, tok, cur);
                v = states_[(size_t) v].link;
            }
            if (v < 0) {
                states_[(size_t) cur].link = 0;
            } else {
                const int32_t q = find_edge(v, tok);
                if (states_[(size_t) v].len + 1 == states_[(size_t) q].len) {
                    states_[(size_t) cur].link = q;
                } else {
                    const int32_t clone = (int32_t) states_.size();
                    State cst;
                    cst.len  = states_[(size_t) v].len + 1;
                    cst.link = states_[(size_t) q].link;
                    states_.push_back(cst);
                    for (int32_t e = states_[(size_t) q].head_edge; e >= 0; e = edges_[(size_t) e].next_from_state) {
                        set_edge(clone, edges_[(size_t) e].tok, edges_[(size_t) e].next);
                    }
                    while (v >= 0 && find_edge(v, tok) == q) {
                        set_edge(v, tok, clone);
                        v = states_[(size_t) v].link;
                    }
                    states_[(size_t) q].link   = clone;
                    states_[(size_t) cur].link = clone;
                }
            }
            last = cur;
        }

        // O(N) counting sort by descending len to propagate rightmost valid continuation position.
        std::vector<int32_t> cnt(N + 1, 0);
        for (const State & s : states_) {
            ++cnt[(size_t) s.len];
        }
        for (size_t i = 1; i <= N; ++i) {
            cnt[i] += cnt[i - 1];
        }
        std::vector<int32_t> order(states_.size());
        for (int32_t i = (int32_t) states_.size() - 1; i >= 0; --i) {
            order[(size_t) (--cnt[(size_t) states_[(size_t) i].len])] = i;
        }
        for (int32_t idx = (int32_t) order.size() - 1; idx >= 0; --idx) {
            const int32_t u = order[(size_t) idx];
            const State & su = states_[(size_t) u];
            if (su.has_valid && su.link >= 0) {
                State & sp = states_[(size_t) su.link];
                if (!sp.has_valid || su.last_valid_pos > sp.last_valid_pos) {
                    sp.last_valid_pos = su.last_valid_pos;
                    sp.has_valid      = true;
                }
            }
        }
    }

    Match match(const std::vector<int32_t> & hist, int min_match, int max_match) const {
        if (empty() || hist.empty() || max_match <= 0) {
            return {};
        }
        const size_t total = hist.size();
        const size_t L     = std::min<size_t>(total, (size_t) max_match);
        int32_t v       = 0;
        int     cur_len = 0;
        for (size_t i = total - L; i < total; ++i) {
            const int32_t tok = hist[i];
            int32_t nx = find_edge(v, tok);
            while (v >= 0 && nx < 0) {
                v       = states_[(size_t) v].link;
                cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
                nx      = (v >= 0) ? find_edge(v, tok) : -1;
            }
            if (v < 0) {
                v       = 0;
                cur_len = 0;
            } else {
                v = nx;
                ++cur_len;
            }
        }
        while (v > 0 && !states_[(size_t) v].has_valid) {
            v       = states_[(size_t) v].link;
            cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
        }
        if (v > 0 && states_[(size_t) v].has_valid && cur_len >= min_match) {
            const size_t cont = (size_t) states_[(size_t) v].last_valid_pos + 1;
            if (cont < tokens_.size() && tokens_[cont] != kShadowSentinel) {
                return { cur_len, cont };
            }
        }
        return {};
    }

    int emit(size_t cont_pos, int max_k, int32_t * out) const {
        int k = 0;
        const size_t N = tokens_.size();
        for (size_t p = cont_pos; p < N && k < max_k; ++p) {
            if (tokens_[p] == kShadowSentinel) {
                break;
            }
            out[k++] = tokens_[p];
        }
        return k;
    }

private:
    struct State {
        int32_t  link           = -1;
        int32_t  len            = 0;
        int32_t  head_edge      = -1;
        uint32_t last_valid_pos = 0;
        bool     has_valid      = false;
    };

    struct Edge {
        int32_t state           = -1;
        int32_t tok             = 0;
        int32_t next            = -1;
        int32_t next_from_state = -1;
    };

    static uint64_t edge_key(int32_t st, int32_t tok) {
        return ((uint64_t) (uint32_t) st << 32) | (uint32_t) tok;
    }

    int32_t find_edge(int32_t st, int32_t tok) const {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix64(k) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                return edges_[idx].next;
            }
            idx = (idx + 1) & edge_mask_;
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t target) {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix64(k) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                edges_[idx].next = target;
                return;
            }
            idx = (idx + 1) & edge_mask_;
        }
        edges_[idx].state           = st;
        edges_[idx].tok             = tok;
        edges_[idx].next            = target;
        edges_[idx].next_from_state = states_[(size_t) st].head_edge;
        states_[(size_t) st].head_edge = (int32_t) idx;
    }

    std::vector<int32_t> tokens_;
    std::vector<State>   states_;
    std::vector<Edge>    edges_;
    size_t               edge_mask_ = 0;
};

struct SilenceTracker {
    static constexpr int kWindow       = 8;
    static constexpr int kSilentRounds = 16;

    std::array<uint8_t, kWindow> ring{};
    int count      = 0;
    int pos        = 0;
    int silent_for = 0;

    void reset() {
        ring.fill(0);
        count      = 0;
        pos        = 0;
        silent_for = 0;
    }

    bool check_and_tick() {
        if (silent_for > 0) {
            --silent_for;
            return true;
        }
        return false;
    }

    void observe(int proposed, int accepted) {
        if (proposed <= 0) {
            return;
        }
        ring[(size_t) pos] = accepted > 0 ? 1u : 0u;
        pos = (pos + 1) % kWindow;
        if (count < kWindow) {
            ++count;
        }
        if (count == kWindow) {
            int hits = 0;
            for (uint8_t h : ring) {
                hits += (int) h;
            }
            if (hits == 0) {
                silent_for = kSilentRounds;
                ring.fill(0);
                count = 0;
                pos   = 0;
            }
        }
    }
};

struct JsonCueState {
    bool triggered       = false;
    bool saw_json_struct = false;
    bool prev_backslash  = false;
    bool pending_bs_n    = false;
    int  esc_quote_count = 0;
    char tail[4]         = {};
    int  tail_len        = 0;

    void reset() {
        triggered       = false;
        saw_json_struct = false;
        prev_backslash  = false;
        pending_bs_n    = false;
        esc_quote_count = 0;
        tail_len        = 0;
    }

    void push_byte(char c, bool struct_only) {
        if (triggered) {
            return;
        }
        if (tail_len == 4) {
            tail[0] = tail[1];
            tail[1] = tail[2];
            tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (!saw_json_struct) {
            if (tail_len >= 2) {
                const char a = tail[tail_len - 2];
                const char b = tail[tail_len - 1];
                if ((a == '{' || a == '[') && b == '"') {
                    saw_json_struct = true;
                }
            }
            if (tail_len >= 3) {
                const char a = tail[tail_len - 3];
                const char b = tail[tail_len - 2];
                const char d = tail[tail_len - 1];
                if (a == '"' && b == ':' && d == '"') {
                    saw_json_struct = true;
                }
            }
            if (tail_len == 4) {
                if (tail[0] == '"' && tail[1] == ':' && (tail[2] == ' ' || tail[2] == '\t') && tail[3] == '"') {
                    saw_json_struct = true;
                }
            }
        }
        if (struct_only) {
            return;
        }
        if (pending_bs_n) {
            pending_bs_n = false;
            if (!(c >= 'a' && c <= 'z')) {
                triggered = true;
                return;
            }
        }
        if (prev_backslash) {
            prev_backslash = false;
            if (c == 'n') {
                if (saw_json_struct) {
                    triggered = true;
                    return;
                }
                pending_bs_n = true;
                return;
            }
            if (c == '"') {
                if (saw_json_struct || ++esc_quote_count >= 2) {
                    triggered = true;
                    return;
                }
                return;
            }
        } else if (c == '\\') {
            prev_backslash = true;
        }
    }

    void feed_piece(const char * data, size_t len, bool struct_only = false) {
        if (triggered || data == nullptr || len == 0) {
            return;
        }
        for (size_t i = 0; i < len && !triggered; ++i) {
            push_byte(data[i], struct_only);
        }
    }
};

struct DiffCueState {
    static constexpr uint32_t kPairWindowBytes = 256;

    bool     triggered       = false;
    bool     saw_hdr_minus   = false;
    bool     saw_hdr_plus    = false;
    uint32_t bytes_seen      = 0;
    uint32_t last_minus_byte = 0;
    uint32_t last_plus_byte  = 0;
    bool     has_minus       = false;
    bool     has_plus        = false;
    char     tail[4]         = {};
    int      tail_len        = 0;

    void reset() {
        triggered       = false;
        saw_hdr_minus   = false;
        saw_hdr_plus    = false;
        bytes_seen      = 0;
        last_minus_byte = 0;
        last_plus_byte  = 0;
        has_minus       = false;
        has_plus        = false;
        tail_len        = 0;
    }

    void push_byte(char c) {
        if (triggered) {
            return;
        }
        ++bytes_seen;
        if (tail_len == 4) {
            tail[0] = tail[1];
            tail[1] = tail[2];
            tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (tail_len >= 2) {
            const char a = tail[tail_len - 2];
            const char b = tail[tail_len - 1];
            if (a == '\n' && b == '-') {
                last_minus_byte = bytes_seen;
                has_minus       = true;
            }
            if (a == '\n' && b == '+') {
                last_plus_byte = bytes_seen;
                has_plus       = true;
            }
        }
        if (tail_len == 4) {
            if (tail[0] == '@' && tail[1] == '@' && tail[2] == ' ' && tail[3] == '-') {
                triggered = true;
                return;
            }
            if (tail[0] == '-' && tail[1] == '-' && tail[2] == '-' && tail[3] == ' ') {
                saw_hdr_minus = true;
            }
            if (tail[0] == '+' && tail[1] == '+' && tail[2] == '+' && tail[3] == ' ') {
                saw_hdr_plus = true;
            }
        }
        if (saw_hdr_minus && saw_hdr_plus) {
            triggered = true;
            return;
        }
        if (has_minus && has_plus) {
            const uint32_t dist = (last_minus_byte > last_plus_byte)
                ? (last_minus_byte - last_plus_byte)
                : (last_plus_byte - last_minus_byte);
            if (dist <= kPairWindowBytes) {
                triggered = true;
            }
        }
    }

    void feed_piece(const char * data, size_t len) {
        if (triggered || data == nullptr || len == 0) {
            return;
        }
        for (size_t i = 0; i < len && !triggered; ++i) {
            push_byte(data[i]);
        }
    }
};

int detect_contiguous_digit0(const llama_vocab * vocab) {
    if (vocab == nullptr) {
        return -1;
    }
    int32_t ids[10];
    for (int d = 0; d < 10; ++d) {
        char ch = (char) ('0' + d);
        llama_token tok[4];
        const int32_t n = llama_tokenize(vocab, &ch, 1, tok, 4, false, false);
        if (n != 1) {
            return -1;
        }
        ids[d] = tok[0];
        if (d > 0 && ids[d] != ids[d - 1] + 1) {
            return -1;
        }
    }
    return ids[0];
}

} // namespace

int common_numeric_progression_draft(const std::vector<int32_t> & h, int d0, int max_k, int32_t * out) {
    const int n = (int) h.size();
    if (d0 < 0 || n < 8 || max_k <= 0) {
        return 0;
    }
    auto isd = [&](int t) { return t >= d0 && t < d0 + 10; };
    const int W = std::min(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int i = n - W; i < n;) {
        const bool d = isd(h[i]);
        int j = i + 1;
        while (j < n && isd(h[j]) == d) {
            ++j;
        }
        segs.push_back({ i, j, d });
        i = j;
    }
    if (segs.size() > 1) {
        segs.erase(segs.begin());
    }
    std::vector<int> ns;
    for (size_t k = 0; k < segs.size(); ++k) {
        if (segs[k].num) {
            ns.push_back((int) k);
        }
    }
    const int m = (int) ns.size();
    if (m < 4) {
        return 0;
    }
    const bool ends_num = segs.back().num;
    const int  kn       = ends_num ? m - 1 : m;
    std::vector<long long> val(kn, -1);
    for (int i = 0; i < kn; ++i) {
        const Seg & g = segs[ns[i]];
        if (g.e - g.s > 12) {
            continue;
        }
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) {
            x = x * 10 + (h[j] - d0);
        }
        val[i] = x;
    }

    auto sep_len = [&](int i) {
        const Seg & g = segs[ns[i] + 1];
        return g.e - g.s;
    };
    auto sep_tok = [&](int i, int j) {
        return h[segs[ns[i] + 1].s + j];
    };
    auto sep_eq = [&](int a, int b) {
        if (sep_len(a) != sep_len(b)) {
            return false;
        }
        for (int j = 0; j < sep_len(a); ++j) {
            if (sep_tok(a, j) != sep_tok(b, j)) {
                return false;
            }
        }
        return true;
    };

    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) {
            break;
        }
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) {
            same = sep_eq(i, i - p);
        }
        if (!same) {
            continue;
        }
        auto tsep = [&](int c) {
            int j = m - 2;
            while (j >= 0 && j % p != c) {
                --j;
            }
            return j;
        };
        ColFit fits[8];
        bool fitted[8] = {};
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1;
            for (int i = kn - 1; i >= 0 && (int) v.size() < 6; --i) {
                if (i % p == c) {
                    if (val[i] < 0) {
                        v.clear();
                        break;
                    }
                    if (last < 0) {
                        last = i;
                    }
                    v.push_back(val[i]);
                }
            }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && fit_column(v, fits[c])) {
                fits[c].at = last;
                fitted[c]  = true;
            }
        }
        auto number_at = [&](int idx, long long & x) {
            const int c = idx % p;
            if (!fitted[c]) {
                return false;
            }
            ColFit & f = fits[c];
            while (f.at < idx) {
                x = f.advance();
                f.at += p;
            }
            return x >= 0;
        };

        std::vector<int32_t> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) {
                continue;
            }
            const std::string d = std::to_string(x);
            const Seg & g = segs.back();
            const int lp = g.e - g.s;
            if ((int) d.size() < lp) {
                continue;
            }
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) {
                pre = (d[j] - '0') == (h[g.s + j] - d0);
            }
            if (!pre) {
                continue;
            }
            for (size_t j = (size_t) lp; j < d.size(); ++j) {
                toks.push_back(d0 + (d[j] - '0'));
            }
            const int t = tsep(idx % p);
            if (t < 0) {
                continue;
            }
            for (int j = 0; j < sep_len(t); ++j) {
                toks.push_back(sep_tok(t, j));
            }
        } else {
            const int t = tsep(idx % p);
            if (t < 0) {
                continue;
            }
            const Seg & g = segs.back();
            const int lp = g.e - g.s;
            if (lp > sep_len(t)) {
                continue;
            }
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) {
                pre = h[g.s + j] == sep_tok(t, j);
            }
            if (!pre) {
                continue;
            }
            for (int j = lp; j < sep_len(t); ++j) {
                toks.push_back(sep_tok(t, j));
            }
        }

        while ((int) toks.size() < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) {
                break;
            }
            const std::string d = std::to_string(x);
            for (char ch : d) {
                toks.push_back(d0 + (ch - '0'));
            }
            const int t = tsep(idx % p);
            if (t < 0) {
                break;
            }
            for (int j = 0; j < sep_len(t); ++j) {
                toks.push_back(sep_tok(t, j));
            }
        }

        const int k = std::min<int>(max_k, (int) toks.size());
        if (k <= 0) {
            continue;
        }
        for (int i = 0; i < k; ++i) {
            out[i] = toks[i];
        }
        return k;
    }
    return 0;
}

struct common_suffix_drafter::ShadowState {
    const llama_vocab * vocab = nullptr;

    size_t prompt_len          = 0;
    size_t cue_scanned         = 0;
    bool   prompt_tail_checked = false;

    JsonCueState   json_cue;
    DiffCueState   diff_cue;
    bool           json_built = false;
    bool           diff_built = false;
    ShadowSam      json_sam;
    ShadowSam      diff_sam;
    SilenceTracker json_silence;
    SilenceTracker diff_silence;

    bool        prompt_decoded = false;
    std::string prompt_raw;

    void reset_session() {
        prompt_len          = 0;
        cue_scanned         = 0;
        prompt_tail_checked = false;
        json_cue.reset();
        diff_cue.reset();
        json_built = false;
        diff_built = false;
        json_sam.clear();
        diff_sam.clear();
        json_silence.reset();
        diff_silence.reset();
        prompt_decoded = false;
        prompt_raw.clear();
    }

    bool token_piece(int32_t tok, char * buf, int32_t buf_sz, int32_t & out_len) const {
        if (vocab == nullptr) {
            return false;
        }
        const int32_t n = llama_token_to_piece(vocab, tok, buf, buf_sz, 0, false);
        if (n <= 0 || n > buf_sz) {
            return false;
        }
        out_len = n;
        return true;
    }

    bool encode_text(const std::string & text, std::vector<int32_t> & out) const {
        if (vocab == nullptr || text.empty()) {
            return false;
        }
        const int32_t est = (int32_t) text.size() + 16;
        out.resize((size_t) est);
        int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), est, false, false);
        if (n < 0) {
            out.resize((size_t) (-n));
            n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), -n, false, false);
        }
        if (n <= 0) {
            out.clear();
            return false;
        }
        out.resize((size_t) n);
        return true;
    }

    bool ensure_prompt_decoded(const std::vector<int32_t> & hist) {
        if (prompt_decoded) {
            return !prompt_raw.empty();
        }
        prompt_decoded = true;
        if (vocab == nullptr || prompt_len == 0) {
            return false;
        }
        const size_t n_avail = std::min(prompt_len, hist.size());
        const size_t start   = n_avail > kShadowMaxPromptTokens ? (n_avail - kShadowMaxPromptTokens) : 0;
        const size_t n_tok   = n_avail - start;
        if (n_tok == 0) {
            return false;
        }
        prompt_raw.clear();
        prompt_raw.reserve(n_tok * 4);
        char buf[256];
        for (size_t i = start; i < n_avail; ++i) {
            const int32_t n = llama_token_to_piece(vocab, hist[i], buf, sizeof(buf), 0, false);
            if (n > 0 && n <= (int32_t) sizeof(buf)) {
                prompt_raw.append(buf, (size_t) n);
            } else if (n < 0) {
                std::string big((size_t) (-n), '\0');
                const int32_t n2 = llama_token_to_piece(vocab, hist[i], big.data(), -n, 0, false);
                if (n2 > 0) {
                    prompt_raw.append(big.data(), (size_t) n2);
                }
            }
        }
        return !prompt_raw.empty();
    }

    void ensure_json_built(const std::vector<int32_t> & hist) {
        if (json_built) {
            return;
        }
        json_built = true;
        if (vocab == nullptr || !ensure_prompt_decoded(hist)) {
            return;
        }
        const std::string escaped = shadow_json_escape(prompt_raw);
        if (escaped.size() == prompt_raw.size()) {
            return;
        }
        std::vector<int32_t> toks;
        if (encode_text(escaped, toks) && toks.size() >= 2) {
            json_sam.build(std::move(toks));
        }
    }

    void ensure_diff_built(const std::vector<int32_t> & hist) {
        if (diff_built) {
            return;
        }
        diff_built = true;
        if (vocab == nullptr || !ensure_prompt_decoded(hist)) {
            return;
        }
        std::vector<int32_t> combined;
        std::vector<int32_t> part;
        for (const char pref : { ' ', '-', '+' }) {
            const std::string view = prefix_lines(prompt_raw, pref);
            if (view.empty()) {
                continue;
            }
            part.clear();
            if (encode_text(view, part) && !part.empty()) {
                if (!combined.empty()) {
                    combined.push_back(kShadowSentinel);
                }
                combined.insert(combined.end(), part.begin(), part.end());
            }
        }
        if (combined.size() >= 2) {
            diff_sam.build(std::move(combined));
        }
    }

    void scan_prompt_tail_token(int32_t tok) {
        if (json_cue.saw_json_struct) {
            return;
        }
        char buf[256];
        int32_t len = 0;
        if (token_piece(tok, buf, sizeof(buf), len)) {
            json_cue.feed_piece(buf, (size_t) len, true);
        }
    }

    void scan_token(int32_t tok, JsonCueState & jc, DiffCueState & dc) const {
        if (jc.triggered && dc.triggered) {
            return;
        }
        char buf[256];
        int32_t len = 0;
        if (token_piece(tok, buf, sizeof(buf), len)) {
            if (!jc.triggered) {
                jc.feed_piece(buf, (size_t) len, false);
            }
            if (!dc.triggered) {
                dc.feed_piece(buf, (size_t) len);
            }
        }
    }
};

common_suffix_drafter::common_suffix_drafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match))
    , max_match_(std::max(min_match_, max_match)) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) {
        cap <<= 1;
    }
    table3_.assign(cap, Slot{});
    table6_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(std::min<size_t>(capacity_tokens, 65536));
}

common_suffix_drafter::~common_suffix_drafter() = default;
common_suffix_drafter::common_suffix_drafter(common_suffix_drafter &&) noexcept = default;
common_suffix_drafter & common_suffix_drafter::operator=(common_suffix_drafter &&) noexcept = default;

void common_suffix_drafter::set_vocab(const llama_vocab * vocab) {
    if (!shadow_) {
        shadow_ = std::make_unique<ShadowState>();
    }
    shadow_->vocab = vocab;
    digit0_        = detect_contiguous_digit0(vocab);
}

void common_suffix_drafter::set_prompt_len(size_t prompt_len) {
    if (!shadow_) {
        shadow_ = std::make_unique<ShadowState>();
    }
    shadow_->prompt_len = prompt_len;
    if (shadow_->cue_scanned < prompt_len) {
        shadow_->cue_scanned = prompt_len;
    }
    shadow_->prompt_tail_checked = false;
}

void common_suffix_drafter::observe(int proposed, int accepted) {
    if (!shadow_ || proposed <= 0) {
        return;
    }
    if (last_source_ == 3) {
        shadow_->json_silence.observe(proposed, accepted);
    } else if (last_source_ == 4) {
        shadow_->diff_silence.observe(proposed, accepted);
    }
}

void common_suffix_drafter::reset() {
    hist_.clear();
    std::fill(table3_.begin(), table3_.end(), Slot{});
    std::fill(table6_.begin(), table6_.end(), Slot{});
    last_match_   = 0;
    last_source_  = 0;
    last_hit_end_ = 0;
    last_hit_cur_ = 0;
    has_cursor_   = false;
    if (shadow_) {
        shadow_->reset_session();
    }
}

void common_suffix_drafter::sync_prefix(const int32_t * tokens, size_t n) {
    if (n < hist_.size()) {
        const size_t prev_plen = shadow_ ? shadow_->prompt_len : 0;
        reset();
        if (prev_plen > 0) {
            set_prompt_len(std::min(prev_plen, n));
        }
        append(tokens, n);
        return;
    }
    if (!hist_.empty()) {
        // Fast check on tail and midpoint to detect slot reuse without begin()
        const size_t tail = hist_.size() - 1;
        const size_t mid  = hist_.size() / 2;
        if (tokens[tail] != hist_[tail] || tokens[mid] != hist_[mid] || tokens[0] != hist_[0]) {
            reset();
            set_prompt_len(n);
            append(tokens, n);
            return;
        }
    }
    if (n > hist_.size()) {
        append(tokens + hist_.size(), n - hist_.size());
    }
}

uint64_t common_suffix_drafter::key3_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2];
    const uint64_t b = (uint32_t) hist_[end - 1];
    const uint64_t c = (uint32_t) hist_[end];
    return mix64(a * 0x9E3779B97F4A7C15ULL ^ mix64(b + 0x632BE59BD9B4E019ULL) ^ (c << 1)) | 1ULL;
}

uint64_t common_suffix_drafter::key6_at(size_t end) const {
    uint64_t h = 0x517cc1b727220a95ULL;
    for (int i = 5; i >= 0; --i) {
        h = mix64(h ^ ((uint64_t) (uint32_t) hist_[end - (size_t) i] + 0x9E3779B97F4A7C15ULL));
    }
    return h | 1ULL;
}

common_suffix_drafter::Slot * common_suffix_drafter::find_slot(std::vector<Slot> & tab, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot & s = tab[i];
        if (s.key == key) {
            return &s;
        }
        if (s.key == 0) {
            if (!insert) {
                return nullptr;
            }
            s.key = key;
            return &s;
        }
    }
    return nullptr;
}

void common_suffix_drafter::append(const int32_t * tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end >= 2) {
            if (Slot * s = find_slot(table3_, key3_at(end), true)) {
                for (int w = kWays - 1; w > 0; --w) {
                    s->pos[w] = s->pos[w - 1];
                }
                s->pos[0] = (uint32_t) end;
                if (s->n < kWays) {
                    ++s->n;
                }
            }
        }
        if (end >= 5) {
            if (Slot * s6 = find_slot(table6_, key6_at(end), true)) {
                for (int w = kWays - 1; w > 0; --w) {
                    s6->pos[w] = s6->pos[w - 1];
                }
                s6->pos[0] = (uint32_t) end;
                if (s6->n < kWays) {
                    ++s6->n;
                }
            }
        }
    }
}

int common_suffix_drafter::propose_plain(int max_k, int32_t * out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) {
        return 0;
    }
    const size_t cur = n - 1;
    size_t best_end = 0;
    int    best_len = 0;

    auto eval_cand = [&](size_t p) {
        if (p >= cur) {
            return;
        }
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) {
            ++len;
        }
        if (len > best_len) {
            best_len = len;
            best_end = p;
        }
    };

    // 1) O(1) sequential cursor hint
    if (has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        if (adv <= 256 && last_hit_end_ + adv < cur) {
            eval_cand(last_hit_end_ + adv);
        }
    }

    // 2) 6-gram index (immune to high-frequency 3-token code trigram collisions)
    if (cur >= 5 && best_len < max_match_) {
        if (const Slot * s6 = find_slot(table6_, key6_at(cur), false)) {
            for (int w = 0; w < s6->n; ++w) {
                eval_cand(s6->pos[w]);
            }
        }
    }

    // 3) 3-gram fallback for shorter matches
    if (best_len < max_match_) {
        if (const Slot * s = find_slot(table3_, key3_at(cur), false)) {
            for (int w = 0; w < s->n; ++w) {
                eval_cand(s->pos[w]);
            }
        }
    }

    if (best_len < min_match_) {
        return 0;
    }
    last_match_   = best_len;
    last_hit_end_ = best_end;
    last_hit_cur_ = cur;
    has_cursor_   = true;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) {
        out[k++] = hist_[q];
    }
    return k;
}

int common_suffix_drafter::propose_impl(size_t committed_len, int max_k, int32_t * out) {
    last_source_ = 0;
    int nn = 0;
    int32_t nb[16];
    if (digit0_ >= 0) {
        nn = common_numeric_progression_draft(hist_, digit0_, std::min(max_k, 16), nb);
    }
    const int nl = propose_plain(max_k, out);
    if (nn > 0 && nn >= nl) {
        std::copy(nb, nb + nn, out);
        last_match_  = max_match_;
        last_source_ = 2;
        return nn;
    }
    if (nl > 0) {
        last_source_ = 1;
    }

    // Fast path: confident full-length raw hit or no vocab / still inside prompt.
    if (max_k <= 0 || (nl >= max_k && last_match_ >= 12)) {
        return nl;
    }
    if (!shadow_ || shadow_->vocab == nullptr || shadow_->prompt_len == 0 || hist_.size() <= shadow_->prompt_len) {
        return nl;
    }

    if (!shadow_->prompt_tail_checked && shadow_->prompt_len > 0) {
        shadow_->prompt_tail_checked = true;
        const size_t pend   = std::min(shadow_->prompt_len, hist_.size());
        const size_t pstart = pend > 16 ? (pend - 16) : 0;
        for (size_t i = pstart; i < pend; ++i) {
            shadow_->scan_prompt_tail_token(hist_[i]);
        }
    }

    if (shadow_->cue_scanned < shadow_->prompt_len) {
        shadow_->cue_scanned = shadow_->prompt_len;
    }
    const size_t scan_lim = std::min(committed_len, hist_.size());
    while (shadow_->cue_scanned < scan_lim) {
        shadow_->scan_token(hist_[shadow_->cue_scanned], shadow_->json_cue, shadow_->diff_cue);
        ++shadow_->cue_scanned;
    }

    bool want_json = shadow_->json_cue.triggered;
    bool want_diff = shadow_->diff_cue.triggered;
    if (hist_.size() > committed_len && (!want_json || !want_diff)) {
        JsonCueState j_probe = shadow_->json_cue;
        DiffCueState d_probe = shadow_->diff_cue;
        for (size_t i = std::max(committed_len, shadow_->prompt_len); i < hist_.size(); ++i) {
            shadow_->scan_token(hist_[i], j_probe, d_probe);
            if (j_probe.triggered && d_probe.triggered) {
                break;
            }
        }
        want_json = j_probe.triggered;
        want_diff = d_probe.triggered;
    }
    if (!want_json && !want_diff) {
        return nl;
    }

    int best_src = 0;
    ShadowSam::Match best_m{};
    if (want_json && !shadow_->json_silence.check_and_tick()) {
        shadow_->ensure_json_built(hist_);
        const ShadowSam::Match m = shadow_->json_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) {
            best_m   = m;
            best_src = 3;
        }
    }
    if (want_diff && !shadow_->diff_silence.check_and_tick()) {
        shadow_->ensure_diff_built(hist_);
        const ShadowSam::Match m = shadow_->diff_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) {
            best_m   = m;
            best_src = 4;
        }
    }

    if (best_src != 0 && (nl == 0 || best_m.len > last_match_)) {
        const ShadowSam & sam = (best_src == 3) ? shadow_->json_sam : shadow_->diff_sam;
        const int sk = sam.emit(best_m.cont_pos, max_k, out);
        if (sk > 0) {
            last_match_  = best_m.len;
            last_source_ = best_src;
            return sk;
        }
    }
    return nl;
}

int common_suffix_drafter::propose_after(const int32_t * extra, int n_extra, int max_k, int32_t * out) {
    if (n_extra <= 0) {
        return propose_impl(hist_.size(), max_k, out);
    }
    const size_t n0       = hist_.size();
    const bool   prev_has = has_cursor_;
    const size_t prev_end = last_hit_end_;
    const size_t prev_cur = last_hit_cur_;
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose_impl(n0, max_k, out);
    hist_.resize(n0);
    has_cursor_   = prev_has;
    last_hit_end_ = prev_end;
    last_hit_cur_ = prev_cur;
    return k;
}
