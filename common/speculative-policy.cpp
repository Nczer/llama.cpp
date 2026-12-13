#include "speculative-policy.h"

#include <algorithm>

namespace {

constexpr double kShape[common_draft_policy::kMaxT + 1] = {
    0.0,  1.0,  1.35, 1.70, 2.05, 2.45, 2.85, 3.25, 3.60,
    3.95, 4.30, 4.65, 5.00, 5.35, 5.70, 6.05, 6.40,
    6.75, 7.10, 7.45, 7.80, 8.15, 8.50, 8.85, 9.20,
    9.55, 9.90, 10.25, 10.60, 10.95, 11.30, 11.65, 12.00
};
constexpr double kResidentRow  = 0.14;
constexpr double kScaleAlpha   = 0.20;
constexpr double kCostAlpha    = 0.10;
constexpr double kBasePrior    = 3.0;
constexpr long   kStale        = 64;
constexpr double kDecay        = 0.97;
constexpr double kPriorQ[common_draft_policy::kBuckets] = { 0.75, 0.88, 0.93, 0.96 };
constexpr double kPriorN       = 4.0;
constexpr int    kProbes       = 3;
constexpr float  kChanceEdge[] = { 0.30f, 0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 0.98f, 0.995f };
constexpr double kChanceDecay  = 0.98;
constexpr double kChancePriorN = 10.0;
constexpr double kProbeChance  = 0.85;

} // namespace

common_draft_policy::common_draft_policy(int max_t, double margin, bool timed, double off_card_share)
    : max_t_(std::clamp(max_t, 1, kMaxT))
    , margin_(margin)
    , timed_(timed) {
    const double w = std::clamp(off_card_share * 2.5, 0.0, 1.0);
    shape_[0] = 0.0;
    shape_[1] = 1.0;
    for (int t = 2; t <= kMaxT; ++t) {
        const double res = 1.0 + kResidentRow * (double) (t - 1);
        shape_[t] = (1.0 - w) * res + w * kShape[t];
    }
}

int common_draft_policy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

bool common_draft_policy::unmeasured(int t) const {
    return base_n_[t] < kBasePrior + kProbes || !recent(t);
}

int common_draft_policy::chance_bin(float chance) {
    int b = 0;
    while (b < kChanceBins - 1 && chance >= kChanceEdge[b]) {
        ++b;
    }
    return b;
}

double common_draft_policy::chance_rate(float chance) const {
    const int    b = chance_bin(chance);
    const double c = std::clamp((double) chance, 0.0, 1.0);
    return (c_ok_[b] + kChancePriorN * c) / (c_n_[b] + kChancePriorN);
}

double common_draft_policy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

bool common_draft_policy::recent(int t) const {
    return base_n_[t] > 0 && round_ - seen_[t] <= kStale;
}

double common_draft_policy::base(int t) const {
    if (recent(t)) {
        return base_[t];
    }
    for (const bool lately : { true, false }) {
        const double b = base_from(t, lately);
        if (b > 0.0) {
            return b;
        }
    }
    return shape_[t];
}

double common_draft_policy::base_from(int t, bool lately) const {
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= kMaxT; ++u) {
        if (u == t || base_n_[u] <= 0 || (lately && !recent(u))) {
            continue;
        }
        if (u < t) {
            below = lo;
            lo    = u;
        } else if (hi == 0) {
            hi = u;
        }
    }
    if (lo > 0 && hi > 0) {
        return base_[lo] + (base_[hi] - base_[lo]) * (double) (t - lo) / (double) (hi - lo);
    }
    if (lo > 0 && below > 0) {
        return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / (double) (lo - below)) * (double) (t - lo);
    }
    if (lo > 0) {
        return base_[lo] * shape_[t] / shape_[lo];
    }
    if (hi > 0) {
        return base_[hi] * shape_[t] / shape_[hi];
    }
    return -1.0;
}

double common_draft_policy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    return (scale_ > 0.0 ? scale_ : 1.0) * base(t);
}

double common_draft_policy::drafter_tokens(const float * chance, int t) const {
    double e   = 1.0;
    double all = 1.0;
    for (int i = 0; i + 1 < t; ++i) {
        all *= chance_rate(chance[i]);
        e   += all;
    }
    return e;
}

common_draft_policy::pick common_draft_policy::lookup_over(int t, double base_rate, int lookup_k, int match) const {
    pick p;
    p.t = t;
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    const int k_lim = std::min(lookup_k, max_t_ - 1);
    for (int k = 1; k <= k_lim; ++k) {
        qi *= q;
        e  += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) {
            best   = r;
            best_t = k + 1;
        }
    }
    if (best_t > 0 && best > base_rate * (1.0 + margin_)) {
        p.lookup = true;
        p.t      = best_t;
        return p;
    }
    const int t_full = k_lim + 1;
    if (t_full > p.t && unmeasured(t_full) && q >= 0.85) {
        p.lookup = true;
        p.t      = t_full;
    }
    return p;
}

common_draft_policy::pick common_draft_policy::choose_lookup_pre(int lookup_k, int match) const {
    pick p;
    if (lookup_k <= 0) {
        return p;
    }
    const double q = lookup_rate(match);
    // Before we have measured the neural drafter, only short-circuit on long confident hits
    if (!has_drafter_rate()) {
        if (match >= 8 && lookup_k >= 6 && q >= 0.85) {
            p.lookup = true;
            p.t      = std::min(lookup_k, max_t_ - 1) + 1;
        }
        return p;
    }
    // Compare expected lookup tok/ms against recent neural drafter tok/ms (which includes draft forward time)
    return lookup_over(1, drafter_rate_ema_, lookup_k, match);
}

common_draft_policy::pick common_draft_policy::choose_lookup_only(int lookup_k, int match) const {
    pick p;
    if (lookup_k <= 0) {
        return p;
    }
    return lookup_over(1, 1.0 / cost_ms(1), lookup_k, match);
}

int common_draft_policy::window(const float * chance, int n, int prev_t, double switch_ms) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    // Quantize neural drafter windows to a small set of sticky graph sizes to preserve CUDA Graph reuse:
    // t in {1, 2, 3, 4, 6, 8, ...} (for n=7 -> {2, 4, 8}, or {2, 3, 4, 6, 8})
    auto is_tier = [&](int t) {
        if (t == prev_t || t == most || t <= 2 || t == 4) {
            return true;
        }
        return (t % 4 == 0);
    };
    double e = 1.0, all = 1.0;
    const double pen1 = (prev_t > 0 && prev_t != 1) ? switch_ms : 0.0;
    double best = 1.0 / (cost_ms(1) + pen1);
    int best_t = 1;
    for (int t = 2; t <= most; ++t) {
        all *= chance_rate(chance[t - 2]);
        e   += all;
        if (!is_tier(t)) {
            continue;
        }
        const double pen = (prev_t > 0 && prev_t != t) ? switch_ms : 0.0;
        const double r = e / (cost_ms(t) + pen);
        if (r > best) {
            best   = r;
            best_t = t;
        }
    }
    if (best_t < most) {
        int next_t = best_t + 1;
        while (next_t < most && !is_tier(next_t)) {
            ++next_t;
        }
        if (unmeasured(next_t)) {
            double joint = 1.0;
            for (int i = 0; i < best_t; ++i) {
                joint *= chance_rate(chance[i]);
            }
            if (joint >= kProbeChance) {
                best_t = next_t;
            }
        }
    }
    return best_t;
}

common_draft_policy::pick common_draft_policy::choose_window(const float * chance, int n, int lookup_k, int match, int prev_t, double switch_ms) const {
    pick p;
    p.t = window(chance, n, prev_t, switch_ms);
    if (lookup_k <= 0) {
        return p;
    }
    return lookup_over(p.t, drafter_tokens(chance, p.t) / cost_ms(p.t), lookup_k, match);
}

void common_draft_policy::observe_chances(const float * chance, int t, int accepted) {
    const int tested = std::min(t - 1, accepted + 1);
    for (int i = 0; i < tested; ++i) {
        const int b = chance_bin(chance[i]);
        c_ok_[b] = kChanceDecay * c_ok_[b] + (i < accepted ? 1.0 : 0.0);
        c_n_[b]  = kChanceDecay * c_n_[b]  + 1.0;
    }
}

void common_draft_policy::observe_cost(int t, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    ++round_;
    if (!timed_) {
        round_ms = shape_[t];
    }
    if (round_ms > 0.0 && round_ms < 500.0) {
        if (scale_ <= 0.0) {
            scale_ = round_ms / shape_[t];
        }
        if (!recent(t)) {
            base_[t]   = base(t);
            base_n_[t] = kBasePrior;
        }
        scale_ += kScaleAlpha * (round_ms / base_[t] - scale_);
        const double w = std::max(kCostAlpha, 1.0 / (base_n_[t] + 1.0));
        base_[t]   = (1.0 - w) * base_[t] + w * (round_ms / scale_);
        base_n_[t] += 1.0;
        seen_[t]   = round_;
    }
}

void common_draft_policy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    observe_cost(t, round_ms);
    if (lookup) {
        const int b = bucket(match);
        ok_[b]  = kDecay * ok_[b]  + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else if (round_ms > 0.0 && round_ms < 500.0) {
        const double rate = (accepted + 1.0) / round_ms;
        drafter_rate_ema_ = drafter_rate_n_ > 0 ? (0.85 * drafter_rate_ema_ + 0.15 * rate) : rate;
        ++drafter_rate_n_;
    }
}

void common_draft_policy::observe_window(const float * chance, int t, int accepted, double round_ms) {
    observe_chances(chance, t, accepted);
    observe(false, t, accepted, 0, round_ms);
}
