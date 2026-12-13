#pragma once

#include <array>

// Online cost-model speculative draft policy (ported from Basalt-Ada DraftPolicy).
// Learns wall-clock cost per verified window size t = 1..32, empirical Bayes calibrated
// per-step drafter acceptance rate across 9 confidence bins, and 4-bucket lookup acceptance
// rate by match length, maximizing expected committed tokens per millisecond.
class common_draft_policy {
public:
    static constexpr int kMaxT    = 32;
    static constexpr int kBuckets = 4;

    explicit common_draft_policy(
            int max_t = 16,
            double margin = 0.03,
            bool timed = true,
            double off_card_share = 0.5);

    struct pick {
        bool lookup = false;
        int  t      = 1; // verified batch size (1 + n_draft)
    };

    // Choose between an estimated drafter rate (tok/ms) and a lookup proposal BEFORE running
    // the neural drafter (when lookup clearly wins, skips the ~2 ms draft forward pass).
    pick choose_lookup_pre(int lookup_k, int match) const;

    // Choose optimal lookup window vs t=1 (for standalone lookup without a neural drafter).
    pick choose_lookup_only(int lookup_k, int match) const;

    // Choose optimal verified window size t in [1..n+1] for a confidence-reporting drafter.
    // `prev_t` is the previous verified batch size; changing t incurs `switch_ms` graph-rebuild penalty.
    int window(const float * chance, int n, int prev_t = 0, double switch_ms = 0.0) const;

    // Head-to-head comparison between a confidence-reporting drafter and a lookup proposal.
    pick choose_window(const float * chance, int n, int lookup_k, int match, int prev_t = 0, double switch_ms = 0.0) const;

    // Observe a completed confidence-reporting drafter round.
    void observe_window(const float * chance, int t, int accepted, double round_ms);

    // Observe only the confidence calibration (when batching makes round_ms shared).
    void observe_chances(const float * chance, int t, int accepted);

    // Observe a completed lookup or neural-drafter round.
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    // Observe wall-clock cost alone.
    void observe_cost(int t, double round_ms);

    double lookup_rate(int match) const;
    double chance_rate(float chance) const;
    double cost_ms(int t) const;
    double drafter_rate_ema() const { return drafter_rate_ema_; }
    bool   has_drafter_rate() const { return drafter_rate_n_ >= 3; }

private:
    static constexpr int kChanceBins = 9;

    static int bucket(int match);
    static int chance_bin(float chance);

    bool   unmeasured(int t) const;
    bool   recent(int t) const;
    double base(int t) const;
    double base_from(int t, bool lately) const;
    double drafter_tokens(const float * chance, int t) const;
    pick   lookup_over(int t, double base_rate, int lookup_k, int match) const;

    int    max_t_;
    double margin_;
    bool   timed_;

    std::array<double, kMaxT + 1> shape_{};
    double scale_ = 0.0;
    std::array<double, kMaxT + 1> base_{}, base_n_{};
    std::array<long,   kMaxT + 1> seen_{};
    long round_ = 0;

    // Separate tracking of neural drafter overhead vs lookup-only round cost
    double drafter_rate_ema_ = 0.0;
    int    drafter_rate_n_   = 0;

    std::array<double, kBuckets>    ok_{}, bad_{};
    std::array<double, kChanceBins> c_ok_{}, c_n_{};
};
