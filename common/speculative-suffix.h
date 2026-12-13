#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_vocab;

// Dual-order (3-gram + 6-gram) suffix drafter with:
//   - O(1) sequential cursor hint for long contiguous code/text copies
//   - Polynomial (degree 0..3) multi-column numeric progression drafter
//   - Lazy Shadow Suffix Automaton (SAM) for JSON-escaped strings and unified diffs
//   - Per-shadow silence tracker so unhelpful shadow views back off automatically
class common_suffix_drafter {
public:
    static constexpr int kWays = 8;

    explicit common_suffix_drafter(
            int min_match = 4,
            int max_match = 64,
            size_t capacity_tokens = 131072);
    ~common_suffix_drafter();

    common_suffix_drafter(common_suffix_drafter &&) noexcept;
    common_suffix_drafter & operator=(common_suffix_drafter &&) noexcept;
    common_suffix_drafter(const common_suffix_drafter &) = delete;
    common_suffix_drafter & operator=(const common_suffix_drafter &) = delete;

    // Bind vocabulary for auto-detecting contiguous ASCII digits '0'..'9' and Shadow SAM codecs.
    void set_vocab(const llama_vocab * vocab);

    // Record prompt length (tokens [0..prompt_len) are the source for Shadow SAM views).
    void set_prompt_len(size_t prompt_len);

    void reset();

    // Incrementally sync history to match `prompt` (handles resets/prefix changes cleanly).
    void sync_prefix(const int32_t * tokens, size_t n);

    // Append raw tokens to the history and index them in the 3-gram and 6-gram tables.
    void append(const int32_t * tokens, size_t n);

    // Propose up to `max_k` continuation tokens after `hist_ + extra[0..n_extra)`.
    // Does not permanently mutate `hist_` or the cursor hint.
    int propose_after(const int32_t * extra, int n_extra, int max_k, int32_t * out);

    // Feedback from the verifier for Shadow SAM silence tracking.
    void observe(int proposed, int accepted);

    // Source of last proposal: 0=none, 1=raw suffix, 2=numeric progression, 3=json shadow, 4=diff shadow.
    int last_source() const { return last_source_; }
    int last_match()  const { return last_match_; }

    size_t size() const { return hist_.size(); }

private:
    struct Slot {
        uint64_t key = 0;
        uint32_t pos[kWays] = {};
        uint8_t  n = 0;
    };

    struct ShadowState;

    uint64_t key3_at(size_t end) const;
    uint64_t key6_at(size_t end) const;
    Slot * find_slot(std::vector<Slot> & tab, uint64_t key, bool insert);
    int propose_plain(int max_k, int32_t * out);
    int propose_impl(size_t committed_len, int max_k, int32_t * out);

    int    min_match_ = 4;
    int    max_match_ = 64;
    int    digit0_    = -1;
    size_t mask_      = 0;

    std::vector<int32_t> hist_;
    std::vector<Slot>    table3_;
    std::vector<Slot>    table6_;

    int    last_match_   = 0;
    int    last_source_  = 0;
    size_t last_hit_end_ = 0;
    size_t last_hit_cur_ = 0;
    bool   has_cursor_   = false;

    std::unique_ptr<ShadowState> shadow_;
};

// Standalone polynomial numeric progression drafter (exported for unit tests / reuse).
int common_numeric_progression_draft(const std::vector<int32_t> & hist, int digit0, int max_k, int32_t * out);
