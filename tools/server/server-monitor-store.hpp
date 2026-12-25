#pragma once

#include "ggml.h"
#include "json.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace monitor_store {

using json = common_json;

inline int64_t now_epoch_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

// Strip ANSI escape sequences and control chars other than \t
inline std::string sanitize_log_line(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char) s[i];
        if (c == 0x1b && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && !((s[i] >= '@' && s[i] <= '~'))) {
                ++i;
            }
            continue;
        }
        if (c == '\r' || c == '\n') {
            continue;
        }
        out.push_back((char) c);
    }
    return out;
}

inline const char * level_tag(enum ggml_log_level level) {
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: return "ERR";
        case GGML_LOG_LEVEL_WARN:  return "WRN";
        case GGML_LOG_LEVEL_INFO:  return "INF";
        case GGML_LOG_LEVEL_DEBUG: return "DBG";
        case GGML_LOG_LEVEL_CONT:  return "INF";
        default:                   return "OUT";
    }
}

// ---------------------------------------------------------------------------
// In-memory ring buffer for live server logs (/v1/monitor/logs)
// ---------------------------------------------------------------------------
struct log_entry {
    uint64_t    seq   = 0;
    int64_t     ts_ms = 0;
    std::string lvl;
    std::string msg;
};

class log_ring {
    static constexpr size_t MAX_ENTRIES = 1000;
    static constexpr size_t MAX_LINE    = 2048;

    mutable std::mutex    mtx_;
    std::deque<log_entry> entries_;
    uint64_t              next_seq_   = 1;
    uint64_t              warn_total_ = 0;
    uint64_t              err_total_  = 0;

public:
    void push(enum ggml_log_level level, int64_t /*timestamp_us*/, const char * text) {
        if (!text || !*text) {
            return;
        }
        const int64_t ts  = now_epoch_ms();
        const char *  tag = level_tag(level);

        std::lock_guard<std::mutex> lock(mtx_);
        const char * p = text;
        while (*p) {
            const char * nl = std::strchr(p, '\n');
            std::string line = nl ? std::string(p, (size_t) (nl - p)) : std::string(p);
            line = sanitize_log_line(line);
            if (!line.empty()) {
                if (line.size() > MAX_LINE) {
                    line.resize(MAX_LINE);
                    line += "...";
                }
                if (level == GGML_LOG_LEVEL_CONT && !entries_.empty() && entries_.back().msg.size() + line.size() < MAX_LINE) {
                    entries_.back().msg += line;
                } else {
                    log_entry e;
                    e.seq   = next_seq_++;
                    e.ts_ms = ts;
                    e.lvl   = tag;
                    e.msg   = std::move(line);
                    if (level == GGML_LOG_LEVEL_WARN)  ++warn_total_;
                    if (level == GGML_LOG_LEVEL_ERROR) ++err_total_;
                    entries_.push_back(std::move(e));
                    while (entries_.size() > MAX_ENTRIES) {
                        entries_.pop_front();
                    }
                }
            }
            if (!nl) break;
            p = nl + 1;
        }
    }

    json snapshot_json(uint64_t since_seq, size_t limit = 500) const {
        std::lock_guard<std::mutex> lock(mtx_);
        json arr = json::array();
        size_t count = 0;
        for (const auto & e : entries_) {
            if (e.seq <= since_seq) {
                continue;
            }
            arr.push_back({
                {"seq", e.seq},
                {"ts",  e.ts_ms},
                {"lvl", e.lvl},
                {"msg", e.msg},
            });
            if (++count >= limit) {
                break;
            }
        }
        return json::object({
            {"next_seq",   next_seq_ > 1 ? next_seq_ - 1 : 0},
            {"total",      entries_.size()},
            {"warn_total", warn_total_},
            {"err_total",  err_total_},
            {"entries",    arr},
        });
    }

    static void sink_cb(enum ggml_log_level level, int64_t timestamp_us, const char * text, void * ud) {
        if (ud) {
            static_cast<log_ring *>(ud)->push(level, timestamp_us, text);
        }
    }
};

inline log_ring & global_log_ring() {
    static log_ring instance;
    return instance;
}

inline void install_log_sink() {
    static std::once_flag once;
    std::call_once(once, []() {
        common_log_set_sink(common_log_main(), &log_ring::sink_cb, &global_log_ring());
    });
}

// ---------------------------------------------------------------------------
// In-memory ring buffer for API Request Transcript Inspector (/v1/monitor/requests)
// ---------------------------------------------------------------------------
struct transcript_entry {
    uint64_t    id             = 0;
    int         task_id        = -1;
    std::string api;
    std::string path;
    std::string model;
    bool        stream         = false;
    std::string status         = "active"; // "active", "done", "error", "cancelled"
    int         http_status    = 200;
    int64_t     t_start_ms     = 0;
    int64_t     t_first_tok_ms = 0;
    int64_t     t_end_ms       = 0;

    json        req_json;
    std::string preview;
    size_t      n_tools        = 0;

    std::string content;
    std::string thinking;
    json        tool_calls     = json::array();
    json        resp_json;
    std::string error_msg;

    uint64_t    prompt_tokens    = 0;
    uint64_t    reused_tokens    = 0;
    uint64_t    output_tokens    = 0;
    double      prefill_tps      = 0.0;
    double      decode_tps       = 0.0;
    double      duration_s       = 0.0;
    bool        has_hit_rate     = false;
    double      hit_rate         = 0.0;
    uint64_t    draft_tokens     = 0;
    uint64_t    draft_accepted   = 0;
};

class transcript_store {
    static constexpr size_t MAX_ENTRIES   = 64;
    static constexpr size_t MAX_FIELD_LEN = 48 * 1024;
    static constexpr size_t MAX_OUT_LEN   = 96 * 1024;

    mutable std::mutex           mtx_;
    std::deque<transcript_entry> entries_;
    uint64_t                     next_id_ = 1;

    static void cap_string(std::string & s, size_t max_len) {
        if (s.size() > max_len) {
            s.resize(max_len);
            s += "\n...[truncated]";
        }
    }

    static void truncate_json_inplace(json & j, size_t max_str, int depth = 0) {
        if (depth > 16) return;
        if (j.is_string()) {
            std::string s = j.get<std::string>();
            if (s.size() > max_str) {
                s.resize(max_str);
                s += "...[truncated]";
                j = s;
            }
        } else if (j.is_array()) {
            const size_t n = j.size();
            for (size_t i = 0; i < n; ++i) {
                truncate_json_inplace(j[i], max_str, depth + 1);
            }
        } else if (j.is_object()) {
            for (auto entry : j.items()) {
                const std::string & k = entry.key();
                json & val = entry.value();
                if ((k == "url" || k == "data") && val.is_string()) {
                    const std::string v = val.get<std::string>();
                    if (v.size() > 512 && (v.rfind("data:", 0) == 0 || k == "data")) {
                        val = "[binary/base64 omitted: " + std::to_string(v.size()) + " bytes]";
                        continue;
                    }
                }
                truncate_json_inplace(val, max_str, depth + 1);
            }
        }
    }

    static std::string extract_text_from_content(const json & c) {
        if (c.is_string()) {
            return c.get<std::string>();
        }
        if (c.is_array()) {
            std::string acc;
            const size_t n = c.size();
            for (size_t i = 0; i < n; ++i) {
                const json & p = c[i];
                if (!p.is_object()) continue;
                if (p.contains("text") && p.at("text").is_string()) {
                    if (!acc.empty()) acc += " ";
                    acc += p.at("text").get<std::string>();
                } else if (p.contains("type") && p.at("type").is_string() && p.at("type").get<std::string>() != "text") {
                    if (!acc.empty()) acc += " ";
                    acc += "[" + p.at("type").get<std::string>() + "]";
                }
            }
            return acc;
        }
        return "";
    }

    static std::string make_preview(const json & req) {
        std::string s;
        if (req.is_object()) {
            if (req.contains("messages") && req.at("messages").is_array() && !req.at("messages").empty()) {
                const json & msgs = req.at("messages");
                for (size_t i = msgs.size(); i-- > 0; ) {
                    const json & m = msgs[i];
                    if (m.is_object() && m.value("role", "") == "user" && m.contains("content")) {
                        s = extract_text_from_content(m.at("content"));
                        if (!s.empty()) break;
                    }
                }
                if (s.empty() && msgs.back().is_object() && msgs.back().contains("content")) {
                    s = extract_text_from_content(msgs.back().at("content"));
                }
            } else if (req.contains("input")) {
                const json & inp = req.at("input");
                if (inp.is_string()) {
                    s = inp.get<std::string>();
                } else if (inp.is_array() && !inp.empty()) {
                    const json & last = inp.back();
                    s = extract_text_from_content(last.is_object() && last.contains("content") ? last.at("content") : last);
                }
            } else if (req.contains("prompt") && req.at("prompt").is_string()) {
                s = req.at("prompt").get<std::string>();
            }
        }
        std::string clean;
        clean.reserve(std::min<size_t>(s.size(), 140));
        bool prev_sp = false;
        for (char c : s) {
            if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
                if (!prev_sp && !clean.empty()) {
                    clean.push_back(' ');
                    prev_sp = true;
                }
            } else {
                clean.push_back(c);
                prev_sp = false;
            }
            if (clean.size() >= 120) break;
        }
        return clean;
    }

public:
    static std::string make_session_preview(const json & req) {
        auto clean_str = [](const std::string & s, size_t max_len) {
            std::string out;
            out.reserve(std::min<size_t>(s.size(), max_len + 8));
            bool prev_sp = false;
            for (char c : s) {
                if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
                    if (!prev_sp && !out.empty()) {
                        out.push_back(' ');
                        prev_sp = true;
                    }
                } else {
                    out.push_back(c);
                    prev_sp = false;
                }
                if (out.size() >= max_len) break;
            }
            while (!out.empty() && out.back() == ' ') out.pop_back();
            return out;
        };

        std::string last_user;
        std::string first_user;
        if (req.is_object() && req.contains("messages") && req.at("messages").is_array()) {
            const json & msgs = req.at("messages");
            for (const auto & m : msgs) {
                if (m.is_object() && m.value("role", "") == "user" && m.contains("content")) {
                    std::string t = clean_str(extract_text_from_content(m.at("content")), 80);
                    if (!t.empty()) {
                        if (first_user.empty()) first_user = t;
                        last_user = std::move(t);
                    }
                }
            }
            if (last_user.size() >= 20) return last_user;
            if (!first_user.empty()) return first_user;
            if (!last_user.empty()) return last_user;
        }
        return clean_str(make_preview(req), 80);
    }

private:
    transcript_entry * find_by_id(uint64_t id) {
        for (auto & e : entries_) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    transcript_entry * find_by_task_id(int task_id) {
        if (task_id < 0) return nullptr;
        for (auto & e : entries_) {
            if (e.task_id == task_id) return &e;
        }
        return nullptr;
    }

    static json summary_of(const transcript_entry & e) {
        const double ttft_ms = (e.t_first_tok_ms > 0 && e.t_first_tok_ms >= e.t_start_ms)
            ? (double) (e.t_first_tok_ms - e.t_start_ms) : -1.0;
        double dur = e.duration_s;
        if (dur <= 0.0 && e.t_start_ms > 0) {
            const int64_t ref = e.t_end_ms > 0 ? e.t_end_ms : now_epoch_ms();
            dur = std::max(0.0, (double) (ref - e.t_start_ms) / 1000.0);
        }
        json j = json::object({
            {"id",             e.id},
            {"task_id",        e.task_id},
            {"api",            e.api},
            {"path",           e.path},
            {"model",          e.model},
            {"stream",         e.stream},
            {"status",         e.status},
            {"http_status",    e.http_status},
            {"t_start_ms",     e.t_start_ms},
            {"ttft_ms",        ttft_ms},
            {"duration_s",     dur},
            {"preview",        e.preview},
            {"n_tools",        e.n_tools},
            {"has_thinking",   !e.thinking.empty()},
            {"n_tool_calls",   e.tool_calls.is_array() ? e.tool_calls.size() : (size_t) 0},
            {"prompt_tokens",  e.prompt_tokens},
            {"reused_tokens",  e.reused_tokens},
            {"output_tokens",  e.output_tokens},
            {"prefill_tps",    e.prefill_tps},
            {"decode_tps",     e.decode_tps},
            {"hit_rate",       nullptr},
            {"spec_acc",       nullptr},
            {"error",          e.error_msg},
        });
        if (e.has_hit_rate) {
            j["hit_rate"] = e.hit_rate;
        }
        if (e.draft_tokens > 0) {
            j["spec_acc"] = (double) e.draft_accepted / (double) e.draft_tokens;
        }
        return j;
    }

    static void read_timings(transcript_entry & e, const json & obj) {
        if (!obj.is_object() || !obj.contains("timings") || !obj.at("timings").is_object()) {
            return;
        }
        const json & tm = obj.at("timings");
        if (tm.contains("prompt_n") && tm.at("prompt_n").is_number())                       e.prompt_tokens = (uint64_t) tm.at("prompt_n").get<int64_t>();
        if (tm.contains("cache_n") && tm.at("cache_n").is_number())                         e.reused_tokens = (uint64_t) tm.at("cache_n").get<int64_t>();
        if (tm.contains("predicted_n") && tm.at("predicted_n").is_number())                 e.output_tokens = (uint64_t) tm.at("predicted_n").get<int64_t>();
        if (tm.contains("prompt_per_second") && tm.at("prompt_per_second").is_number())     e.prefill_tps   = tm.at("prompt_per_second").get<double>();
        if (tm.contains("predicted_per_second") && tm.at("predicted_per_second").is_number()) e.decode_tps  = tm.at("predicted_per_second").get<double>();
    }

public:
    uint64_t begin_request(
            const std::string & api,
            const std::string & path,
            const std::string & model,
            bool                stream,
            const std::string & raw_body) {
        transcript_entry e;
        e.api        = api;
        e.path       = path;
        e.model      = model;
        e.stream     = stream;
        e.status     = "active";
        e.t_start_ms = now_epoch_ms();

        if (!raw_body.empty()) {
            json parsed = json::parse_no_throw(raw_body);
            if (!parsed.is_discarded()) {
                e.req_json = std::move(parsed);
                truncate_json_inplace(e.req_json, MAX_FIELD_LEN);
                if (e.req_json.is_object()) {
                    if (e.model.empty() && e.req_json.contains("model") && e.req_json.at("model").is_string()) {
                        e.model = e.req_json.at("model").get<std::string>();
                    }
                    if (e.req_json.contains("tools") && e.req_json.at("tools").is_array()) {
                        e.n_tools = e.req_json.at("tools").size();
                    }
                    e.preview = make_preview(e.req_json);
                }
            } else {
                std::string s = raw_body;
                cap_string(s, 4096);
                e.req_json = json::object({{"raw", s}});
            }
        }

        std::lock_guard<std::mutex> lock(mtx_);
        e.id = next_id_++;
        entries_.push_front(std::move(e));
        while (entries_.size() > MAX_ENTRIES) {
            entries_.pop_back();
        }
        return entries_.front().id;
    }

    void bind_task_id(uint64_t id, int task_id) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (auto * e = find_by_id(id)) {
            e->task_id = task_id;
        }
    }

    void append_stream_chunk(uint64_t id, const json & chunk) {
        if (chunk.is_null()) return;
        std::lock_guard<std::mutex> lock(mtx_);
        auto * e = find_by_id(id);
        if (!e) return;

        auto mark_first_tok = [&]() {
            if (e->t_first_tok_ms == 0) {
                e->t_first_tok_ms = now_epoch_ms();
            }
        };

        auto append_oai_tool_deltas = [&](const json & tcs) {
            if (!tcs.is_array()) return;
            for (size_t i = 0; i < tcs.size(); ++i) {
                const json & tc = tcs[i];
                if (!tc.is_object()) continue;
                const size_t idx = (tc.contains("index") && tc.at("index").is_number())
                    ? (size_t) tc.at("index").get<int64_t>()
                    : e->tool_calls.size();
                while (e->tool_calls.size() <= idx) {
                    e->tool_calls.push_back(json::object({
                        {"id", ""},
                        {"type", "function"},
                        {"function", json::object({{"name", ""}, {"arguments", ""}})},
                    }));
                }
                json & dst = e->tool_calls[idx];
                if (tc.contains("id") && tc.at("id").is_string()) {
                    const std::string cid = tc.at("id").get<std::string>();
                    if (!cid.empty()) dst["id"] = cid;
                }
                if (tc.contains("function") && tc.at("function").is_object()) {
                    const json & fn = tc.at("function");
                    if (fn.contains("name") && fn.at("name").is_string()) {
                        dst["function"]["name"] = dst["function"]["name"].get<std::string>() + fn.at("name").get<std::string>();
                    }
                    if (fn.contains("arguments") && fn.at("arguments").is_string()) {
                        std::string a = dst["function"]["arguments"].get<std::string>() + fn.at("arguments").get<std::string>();
                        if (a.size() <= MAX_FIELD_LEN) {
                            dst["function"]["arguments"] = a;
                        }
                    }
                }
            }
            mark_first_tok();
        };

        auto process_one = [&](const json & item) {
            if (!item.is_object()) return;

            // 1. OpenAI chat / completion chunk
            if (item.contains("choices") && item.at("choices").is_array() && !item.at("choices").empty()) {
                const json & c0 = item.at("choices")[0];
                if (c0.is_object() && c0.contains("delta") && c0.at("delta").is_object()) {
                    const json & d = c0.at("delta");
                    if (d.contains("content") && d.at("content").is_string()) {
                        const std::string s = d.at("content").get<std::string>();
                        if (!s.empty()) {
                            mark_first_tok();
                            if (e->content.size() < MAX_OUT_LEN) e->content += s;
                        }
                    }
                    if (d.contains("reasoning_content") && d.at("reasoning_content").is_string()) {
                        const std::string s = d.at("reasoning_content").get<std::string>();
                        if (!s.empty()) {
                            mark_first_tok();
                            if (e->thinking.size() < MAX_OUT_LEN) e->thinking += s;
                        }
                    }
                    if (d.contains("tool_calls")) {
                        append_oai_tool_deltas(d.at("tool_calls"));
                    }
                } else if (c0.is_object() && c0.contains("text") && c0.at("text").is_string()) {
                    const std::string s = c0.at("text").get<std::string>();
                    if (!s.empty()) {
                        mark_first_tok();
                        if (e->content.size() < MAX_OUT_LEN) e->content += s;
                    }
                }
                read_timings(*e, item);
                return;
            }

            // 2. Anthropic SSE / OpenAI Responses event
            if (item.contains("event") || item.contains("type")) {
                const std::string etype = item.contains("event") && item.at("event").is_string()
                    ? item.at("event").get<std::string>()
                    : item.value("type", "");
                const json & data = (item.contains("data") && item.at("data").is_object()) ? item.at("data") : item;
                if (etype == "content_block_start" && data.contains("content_block") && data.at("content_block").is_object()) {
                    const json & cb = data.at("content_block");
                    if (cb.value("type", "") == "tool_use") {
                        e->tool_calls.push_back(json::object({
                            {"id", cb.value("id", "")},
                            {"type", "function"},
                            {"function", json::object({{"name", cb.value("name", "")}, {"arguments", ""}})},
                        }));
                        mark_first_tok();
                    }
                } else if (etype == "content_block_delta" && data.contains("delta") && data.at("delta").is_object()) {
                    const json & d = data.at("delta");
                    const std::string dt = d.value("type", "");
                    if (dt == "text_delta" && d.contains("text") && d.at("text").is_string()) {
                        mark_first_tok();
                        if (e->content.size() < MAX_OUT_LEN) e->content += d.at("text").get<std::string>();
                    } else if (dt == "thinking_delta" && d.contains("thinking") && d.at("thinking").is_string()) {
                        mark_first_tok();
                        if (e->thinking.size() < MAX_OUT_LEN) e->thinking += d.at("thinking").get<std::string>();
                    } else if (dt == "input_json_delta" && d.contains("partial_json") && d.at("partial_json").is_string()) {
                        mark_first_tok();
                        if (!e->tool_calls.empty()) {
                            json & dst = e->tool_calls.back();
                            std::string a = dst["function"]["arguments"].get<std::string>() + d.at("partial_json").get<std::string>();
                            if (a.size() <= MAX_FIELD_LEN) dst["function"]["arguments"] = a;
                        }
                    }
                } else if (etype == "response.output_text.delta" && data.contains("delta") && data.at("delta").is_string()) {
                    mark_first_tok();
                    if (e->content.size() < MAX_OUT_LEN) e->content += data.at("delta").get<std::string>();
                } else if (etype == "response.reasoning_text.delta" && data.contains("delta") && data.at("delta").is_string()) {
                    mark_first_tok();
                    if (e->thinking.size() < MAX_OUT_LEN) e->thinking += data.at("delta").get<std::string>();
                }
                return;
            }

            // 3. Plain /completion chunk
            if (item.contains("content") && item.at("content").is_string()) {
                const std::string s = item.at("content").get<std::string>();
                if (!s.empty()) {
                    mark_first_tok();
                    if (e->content.size() < MAX_OUT_LEN) e->content += s;
                }
            }
        };

        if (chunk.is_array()) {
            for (size_t i = 0; i < chunk.size(); ++i) {
                process_one(chunk[i]);
            }
        } else {
            process_one(chunk);
        }
    }

    void finish_non_stream(uint64_t id, const json & resp, int http_status = 200) {
        std::lock_guard<std::mutex> lock(mtx_);
        auto * e = find_by_id(id);
        if (!e) return;

        e->t_end_ms    = now_epoch_ms();
        e->http_status = http_status;
        e->status      = (http_status >= 400) ? "error" : "done";
        e->resp_json   = resp;
        truncate_json_inplace(e->resp_json, MAX_FIELD_LEN);

        if (resp.is_object()) {
            if (resp.contains("choices") && resp.at("choices").is_array() && !resp.at("choices").empty()) {
                const json & c0 = resp.at("choices")[0];
                if (c0.is_object() && c0.contains("message") && c0.at("message").is_object()) {
                    const json & m = c0.at("message");
                    if (m.contains("content") && m.at("content").is_string()) {
                        e->content = m.at("content").get<std::string>();
                    }
                    if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) {
                        e->thinking = m.at("reasoning_content").get<std::string>();
                    }
                    if (m.contains("tool_calls") && m.at("tool_calls").is_array()) {
                        e->tool_calls = m.at("tool_calls");
                    }
                } else if (c0.is_object() && c0.contains("text") && c0.at("text").is_string()) {
                    e->content = c0.at("text").get<std::string>();
                }
            } else if (resp.contains("content") && resp.at("content").is_array()) {
                const json & arr = resp.at("content");
                for (size_t i = 0; i < arr.size(); ++i) {
                    const json & blk = arr[i];
                    if (!blk.is_object()) continue;
                    const std::string bt = blk.value("type", "");
                    if (bt == "text" && blk.contains("text") && blk.at("text").is_string()) {
                        e->content += blk.at("text").get<std::string>();
                    } else if (bt == "thinking" && blk.contains("thinking") && blk.at("thinking").is_string()) {
                        e->thinking += blk.at("thinking").get<std::string>();
                    } else if (bt == "tool_use") {
                        e->tool_calls.push_back(json::object({
                            {"id", blk.value("id", "")},
                            {"type", "function"},
                            {"function", json::object({
                                {"name", blk.value("name", "")},
                                {"arguments", blk.contains("input") ? blk.at("input").dump_safe() : "{}"},
                            })},
                        }));
                    }
                }
            } else if (resp.contains("content") && resp.at("content").is_string()) {
                e->content = resp.at("content").get<std::string>();
            }
            read_timings(*e, resp);
        }
        cap_string(e->content, MAX_OUT_LEN);
        cap_string(e->thinking, MAX_OUT_LEN);
    }

    void finish_stream(uint64_t id, const std::string & status, const std::string & err = "", int http_status = 200) {
        std::lock_guard<std::mutex> lock(mtx_);
        auto * e = find_by_id(id);
        if (!e) return;
        e->t_end_ms    = now_epoch_ms();
        e->status      = status;
        e->http_status = http_status;
        if (!err.empty()) {
            e->error_msg = err;
        }
        if (e->resp_json.is_null()) {
            json msg = json::object({
                {"role", "assistant"},
                {"content", e->content},
            });
            if (!e->thinking.empty()) {
                msg["reasoning_content"] = e->thinking;
            }
            if (e->tool_calls.is_array() && !e->tool_calls.empty()) {
                msg["tool_calls"] = e->tool_calls;
            }
            e->resp_json = json::object({
                {"streamed", true},
                {"status", e->status},
                {"message", msg},
            });
            if (!e->error_msg.empty()) {
                e->resp_json["error"] = e->error_msg;
            }
        }
    }

    void update_metrics_by_task_id(
            int      task_id,
            uint64_t prompt_tokens,
            uint64_t reused_tokens,
            uint64_t output_tokens,
            double   prefill_tps,
            double   decode_tps,
            double   duration_s,
            bool     has_hit_rate,
            double   hit_rate,
            uint64_t draft_tokens,
            uint64_t draft_accepted) {
        std::lock_guard<std::mutex> lock(mtx_);
        auto * e = find_by_task_id(task_id);
        if (!e) return;
        e->prompt_tokens  = prompt_tokens;
        e->reused_tokens  = reused_tokens;
        e->output_tokens  = output_tokens;
        e->prefill_tps    = prefill_tps;
        e->decode_tps     = decode_tps;
        e->duration_s     = duration_s;
        e->has_hit_rate   = has_hit_rate;
        e->hit_rate       = hit_rate;
        e->draft_tokens   = draft_tokens;
        e->draft_accepted = draft_accepted;
    }

    json list_json() const {
        std::lock_guard<std::mutex> lock(mtx_);
        json arr = json::array();
        size_t active_n = 0;
        size_t error_n  = 0;
        for (const auto & e : entries_) {
            if (e.status == "active") ++active_n;
            if (e.status == "error")  ++error_n;
            arr.push_back(summary_of(e));
        }
        return json::object({
            {"total",    entries_.size()},
            {"active",   active_n},
            {"errors",   error_n},
            {"requests", arr},
        });
    }

    json detail_json(uint64_t id, int task_id = -1) const {
        std::lock_guard<std::mutex> lock(mtx_);
        const transcript_entry * e = nullptr;
        for (const auto & item : entries_) {
            if ((id > 0 && item.id == id) || (task_id >= 0 && item.task_id == task_id)) {
                e = &item;
                break;
            }
        }
        if (!e) {
            return json::object({{"error", "request not found"}});
        }
        json out = summary_of(*e);
        out["request"]    = e->req_json;
        out["response"]   = e->resp_json;
        out["content"]    = e->content;
        out["thinking"]   = e->thinking;
        out["tool_calls"] = e->tool_calls;
        return out;
    }
};

inline transcript_store & global_transcripts() {
    static transcript_store instance;
    return instance;
}

// Single-publisher SSE broadcaster for /api/state/stream (eliminates N-tab polling).
// Lazily spawns one background publisher thread only while >= 1 SSE client is connected.
struct state_stream_hub {
    static constexpr int k_max_clients = 8;

    std::mutex              mtx;
    std::condition_variable cv;
    uint64_t                seq            = 0;
    std::string             latest_payload;
    int                     active_clients = 0;
    bool                    stop           = false;
    std::thread             publisher;
    std::function<std::string()> fetch_fn;

    ~state_stream_hub() {
        shutdown();
    }

    void set_fetcher(std::function<std::string()> fn) {
        std::lock_guard<std::mutex> lock(mtx);
        fetch_fn = std::move(fn);
    }

    void shutdown() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop = true;
            if (publisher.joinable()) {
                to_join = std::move(publisher);
            }
        }
        cv.notify_all();
        if (to_join.joinable()) {
            to_join.join();
        }
    }

    struct sub_guard {
        state_stream_hub * hub = nullptr;
        ~sub_guard() {
            if (hub) {
                std::lock_guard<std::mutex> lock(hub->mtx);
                if (hub->active_clients > 0) {
                    hub->active_clients--;
                }
                hub->cv.notify_all();
            }
        }
    };

    std::shared_ptr<sub_guard> subscribe() {
        std::lock_guard<std::mutex> lock(mtx);
        if (stop || !fetch_fn || active_clients >= k_max_clients) {
            return nullptr;
        }
        active_clients++;
        if (!publisher.joinable()) {
            publisher = std::thread([this]() { run_loop(); });
        }
        cv.notify_all();
        auto g = std::make_shared<sub_guard>();
        g->hub = this;
        return g;
    }

    bool wait_next(uint64_t & last_seq, std::string & out_payload, const std::function<bool()> & should_stop) {
        std::unique_lock<std::mutex> lock(mtx);
        for (int i = 0; i < 4; ++i) {
            if (stop || (should_stop && should_stop())) {
                return false;
            }
            if (seq > last_seq && !latest_payload.empty()) {
                last_seq    = seq;
                out_payload = latest_payload;
                return true;
            }
            cv.wait_for(lock, std::chrono::milliseconds(250), [&]() {
                return stop || seq > last_seq || (should_stop && should_stop());
            });
        }
        if (stop || (should_stop && should_stop())) {
            return false;
        }
        out_payload.clear(); // keep-alive ping
        return true;
    }

private:
    void run_loop() {
        while (true) {
            std::function<std::string()> fn;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [&]() { return stop || active_clients > 0; });
                if (stop) {
                    return;
                }
                fn = fetch_fn;
            }
            std::string snap;
            if (fn) {
                try {
                    snap = fn();
                } catch (...) {
                    snap.clear();
                }
            }
            if (!snap.empty()) {
                std::lock_guard<std::mutex> lock(mtx);
                if (snap != latest_payload || seq == 0) {
                    latest_payload = std::move(snap);
                    seq++;
                    cv.notify_all();
                }
            }
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait_for(lock, std::chrono::milliseconds(500), [&]() {
                return stop || active_clients == 0;
            });
            if (stop) {
                return;
            }
        }
    }
};

} // namespace monitor_store
